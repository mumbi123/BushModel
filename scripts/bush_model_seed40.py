#!/usr/bin/env python
# coding: utf-8
"""
BushModel v10     Complete Training
EfficientNetB4 Dual-Encoder Multi-Task: Segmentation + Classification
TF 2.16.2 | Python 3.12 | RTX 4090 D

PHASE STRATEGY:
  P1 (ep1-40):   seg frozen,      cls trainable, b_tr=8
  P2 (ep41-95):  top-50% seg,     cls trainable, b_tr=4      SaveBestClsCB
  P3 (ep96-185): full seg,        cls FROZEN,    b_tr=4      SaveBestDiceCB
                 (same as train_p3.py: cls frozen, batch=4, val_dice real)

OUTPUT:
  p2_best_cls_seed40.weights.h5      best cls  (~99.91%)
  p3_best_dice_seed40.weights.h5     best dice (~93%+)
  v10_merged_seed40.weights.h5  final merged (P3 seg + P2 cls)
  training_curves_seed40.png     all 3 phases
  confusion_seed40.png           val set confusion matrix
"""

import os, math, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '2'
os.environ['TF_USE_LEGACY_KERAS']   = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from glob import glob
from tqdm import tqdm
import pandas as pd

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, backend as K, mixed_precision
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

for g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(g, True)
mixed_precision.set_global_policy('float32')
print(f"TF={tf.__version__} | float32 | GPUs={len(tf.config.list_physical_devices('GPU'))}")
np.random.seed(40); tf.random.set_seed(40)

#                                                                                                                                                                                        
# PATHS & CONFIG
#                                                                                                                                                                                        
BASE = "/data/yahyaisaac/mml"
P = dict(
    seg_tr_img  = BASE + "/segmentation_task/train/images",
    seg_tr_mask = BASE + "/segmentation_task/train/masks",
    seg_te_img  = BASE + "/segmentation_task/test/images",
    seg_te_mask = BASE + "/segmentation_task/test/masks",
    cls_train   = BASE + "/classification_task/train",
    cls_test    = BASE + "/classification_task/test",
    enc_w       = BASE + "/efficientnetb4_notop.h5",
    out         = BASE + "/output",
)
os.makedirs(P['out'], exist_ok=True)
CLASS_NAMES = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']

C = dict(
    sz        = (512, 512),
    nc        = 4,
    dr        = 0.20,
    b_tr1     = 8,
    b_tr2     = 4,
    b_tr3     = 4,    # same as P2 -- BN stable, val_dice real (no NaN)
    b_val     = 8,
    p1_end    = 40,
    p2_end    = 95,
    p3_end    = 185,
    lr1       = 3e-4,
    lr2       = 3e-5,
    lr3       = 5e-5,
    min_lr    = 1e-6,
    wu1       = 8,
    wu3       = 3,
    seg_w     = 6.0,
    cls_w     = 4.0,
    es_pat    = 25,
    lr_pat    = 8,
    lr_fac    = 0.4,
    glioma_os = 3,
)

CLS_CKPT    = P['out'] + '/p2_best_cls_seed40.weights.h5'
DICE_CKPT   = P['out'] + '/p3_best_dice_seed40.weights.h5'
MERGED_CKPT = P['out'] + '/v10_merged_seed40.weights.h5'

#                                                                                                                                                                                        
# LOSSES
#                                                                                                                                                                                        
def _dice_loss(yt, yp, s=1e-6):
    yt=K.flatten(tf.cast(yt,tf.float32)); yp=K.flatten(tf.cast(yp,tf.float32))
    return 1.-(2.*K.sum(yt*yp)+s)/(K.sum(yt)+K.sum(yp)+s)

def _bnd_loss(yt, yp):
    yt=tf.cast(yt,tf.float32)
    yp=tf.clip_by_value(tf.cast(yp,tf.float32),1e-7,1-1e-7)
    d=tf.nn.max_pool2d(yt,ksize=5,strides=1,padding='SAME')
    e=-tf.nn.max_pool2d(-yt,ksize=5,strides=1,padding='SAME')
    w=1.+4.*tf.cast((d-e)>0.5,tf.float32)
    return tf.reduce_mean(w*(-(yt*tf.math.log(yp)+(1-yt)*tf.math.log(1-yp))))

def _lov_loss(yt, yp):
    yt=tf.cast(tf.reshape(yt,[tf.shape(yt)[0],-1]),tf.float32)
    yp=tf.cast(tf.reshape(yp,[tf.shape(yp)[0],-1]),tf.float32)
    err=tf.abs(yt-yp)
    idx=tf.argsort(err,direction='DESCENDING',axis=1)
    es=tf.gather(err,idx,batch_dims=1); gs=tf.gather(yt,idx,batch_dims=1)
    gts=tf.reduce_sum(gs,axis=1,keepdims=True)
    jac=1.-(gts-tf.cumsum(gs,axis=1)+1e-6)/(gts+tf.cumsum(1.-gs,axis=1)+1e-6)
    grad=tf.concat([jac[:,:1],jac[:,1:]-jac[:,:-1]],axis=1)
    return tf.reduce_mean(tf.reduce_sum(es*tf.stop_gradient(grad),axis=1))

def seg_loss(yt, yp):
    yt=tf.cast(yt,tf.float32); yp=tf.cast(yp,tf.float32)
    return 0.40*_dice_loss(yt,yp)+0.35*_bnd_loss(yt,yp)+0.25*_lov_loss(yt,yp)

_CCE = tf.keras.losses.CategoricalCrossentropy(
    label_smoothing=0.03,
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE)

def cls_loss(yt, yp):
    return _CCE(tf.cast(yt,tf.float32), tf.cast(yp,tf.float32))

#                                                                                                                                                                                        
# METRICS
#                                                                                                                                                                                        
class FDice(keras.metrics.Mean):
    def __init__(self,**kw): super().__init__(name='dice',**kw)
    def update_state(self,yt,yp,sw=None):
        yt=tf.cast(yt,tf.float32); yp=tf.cast(tf.round(yp),tf.float32)
        tp=tf.reduce_sum(yt*yp,axis=[1,2,3])
        fp=tf.reduce_sum((1-yt)*yp,axis=[1,2,3])
        fn=tf.reduce_sum(yt*(1-yp),axis=[1,2,3])
        super().update_state((2*tp+1e-6)/(2*tp+fp+fn+1e-6))

class FIoU(keras.metrics.Mean):
    def __init__(self,**kw): super().__init__(name='fg_iou',**kw)
    def update_state(self,yt,yp,sw=None):
        yt=tf.cast(yt,tf.float32); yp=tf.cast(tf.round(yp),tf.float32)
        has=tf.reduce_any(yt>0.5,axis=[1,2,3])
        tp=tf.reduce_sum(yt*yp,axis=[1,2,3])
        fp=tf.reduce_sum((1-yt)*yp,axis=[1,2,3])
        fn=tf.reduce_sum(yt*(1-yp),axis=[1,2,3])
        iou=tf.where(has,(tp+1e-6)/(tp+fp+fn+1e-6),tf.zeros_like(tp))
        super().update_state(iou,sample_weight=tf.cast(has,tf.float32))

#                                                                                                                                                                                        
# ARCHITECTURE
#                                                                                                                                                                                        
def _cbam(x,pfx):
    ch=x.shape[-1]; r=max(ch//8,8)
    d1=layers.Dense(r,activation='relu',name=f'{pfx}_d1')
    d2=layers.Dense(ch,name=f'{pfx}_d2')
    avg=layers.Reshape((1,1,ch))(layers.GlobalAveragePooling2D(name=f'{pfx}_ca_gap')(x))
    mx =layers.Reshape((1,1,ch))(layers.GlobalMaxPooling2D(name=f'{pfx}_ca_gmp')(x))
    x=layers.Multiply()([x,layers.Activation('sigmoid')(layers.Add()([d2(d1(avg)),d2(d1(mx))]))])
    av2=layers.Lambda(lambda t:tf.reduce_mean(t,axis=-1,keepdims=True),name=f'{pfx}_sa_a')(x)
    mx2=layers.Lambda(lambda t:tf.reduce_max(t, axis=-1,keepdims=True),name=f'{pfx}_sa_m')(x)
    sa=layers.Conv2D(1,7,padding='same',activation='sigmoid',name=f'{pfx}_sa_c')(
       layers.Concatenate(name=f'{pfx}_sa_cc')([av2,mx2]))
    return layers.Multiply()([x,sa])

def _ag(skip,gate,inter,pfx):
    th=layers.Conv2D(inter,1,padding='same',use_bias=False,name=f'{pfx}_th')(skip)
    ph=layers.Conv2D(inter,1,padding='same',use_bias=False,name=f'{pfx}_ph')(gate)
    ps=layers.Conv2D(1,1,padding='same',activation='sigmoid',name=f'{pfx}_ps')(
       layers.Activation('relu')(layers.Add(name=f'{pfx}_add')([th,ph])))
    return layers.Multiply(name=f'{pfx}_mul')([skip,ps])

def _aspp(x,f,pfx):
    sh=x.shape
    b1=layers.Activation('relu')(layers.BatchNormalization()(layers.Conv2D(f,1,padding='same',use_bias=False,name=f'{pfx}_1')(x)))
    b2=layers.Activation('relu')(layers.BatchNormalization()(layers.Conv2D(f,3,dilation_rate=2,padding='same',use_bias=False,name=f'{pfx}_2')(x)))
    b3=layers.Activation('relu')(layers.BatchNormalization()(layers.Conv2D(f,3,dilation_rate=4,padding='same',use_bias=False,name=f'{pfx}_4')(x)))
    b4=layers.Activation('relu')(layers.BatchNormalization()(layers.Conv2D(f,3,dilation_rate=6,padding='same',use_bias=False,name=f'{pfx}_6')(x)))
    th=int(sh[1]) if sh[1] else 16; tw=int(sh[2]) if sh[2] else 16
    b5=layers.Activation('relu')(layers.BatchNormalization()(layers.Conv2D(f,1,padding='same',use_bias=False,name=f'{pfx}_g')(
       layers.Reshape((1,1,sh[-1]))(layers.GlobalAveragePooling2D(name=f'{pfx}_gap')(x)))))
    b5=layers.UpSampling2D((th,tw),interpolation='bilinear',name=f'{pfx}_up')(b5)
    out=layers.Activation('relu')(layers.BatchNormalization()(layers.Conv2D(f,1,padding='same',use_bias=False,name=f'{pfx}_out')(
        layers.Concatenate(name=f'{pfx}_cat')([b1,b2,b3,b4,b5]))))
    return layers.Dropout(0.3,name=f'{pfx}_drop')(out)

def _dec(x,skip,f,pfx,drop,use_cbam):
    x=layers.UpSampling2D((2,2),interpolation='bilinear',name=f'{pfx}_up')(x)
    sk=layers.Conv2D(f,1,padding='same',use_bias=False,name=f'{pfx}_sk')(skip)
    sk=_ag(sk,x,f//2,f'{pfx}_ag')
    x=layers.Conv2D(f,1,padding='same',use_bias=False,name=f'{pfx}_xc')(x)
    x=layers.Concatenate(name=f'{pfx}_cat')([x,sk])
    sc=layers.Conv2D(f,1,padding='same',name=f'{pfx}_sc')(x)
    x=layers.Activation('relu')(layers.BatchNormalization()(
       layers.Conv2D(f,3,padding='same',use_bias=False,name=f'{pfx}_c1')(x)))
    x=layers.BatchNormalization()(
       layers.Conv2D(f,3,padding='same',use_bias=False,name=f'{pfx}_c2')(x))
    x=layers.Activation('relu')(layers.Add(name=f'{pfx}_res')([sc,x]))
    if use_cbam: x=_cbam(x,f'{pfx}_cbam')
    return layers.Dropout(drop,name=f'{pfx}_drop')(x)

def _find_skips(bb,sz):
    kn={sz//2:['block2a_expand_activation','block2a_activation'],
        sz//4:['block3a_expand_activation','block3a_activation'],
        sz//8:['block4a_expand_activation','block4a_activation'],
        sz//16:['block6a_expand_activation','block6a_activation']}
    sk={}
    for size,cands in kn.items():
        for n in cands:
            try: bb.get_layer(n); sk[size]=n; break
            except ValueError: continue
    if len(sk)<4:
        for l in bb.layers:
            try:
                sh=l.output_shape
                if isinstance(sh,list): sh=sh[0]
                if isinstance(sh,tuple) and len(sh)==4 and sh[1] and sh[1] in kn and sh[1] not in sk:
                    sk[sh[1]]=l.name
            except: continue
    return sk

def build_inner(sz=512,nc=4,dr=0.2):
    inp=layers.Input((sz,sz,1),name='input')
    rgb=layers.Concatenate(name='gray_to_rgb')([inp,inp,inp])
    def _bb():
        wp=P['enc_w']
        if os.path.exists(wp):
            b=tf.keras.applications.EfficientNetB4(include_top=False,weights=None,input_shape=(sz,sz,3))
            b.load_weights(wp,by_name=True,skip_mismatch=True)
        else:
            b=tf.keras.applications.EfficientNetB4(include_top=False,weights='imagenet',input_shape=(sz,sz,3))
        return b
    bb_seg=_bb(); sk=_find_skips(bb_seg,sz)
    if len(sk)<4: raise ValueError(f"Only {len(sk)}/4 skips")
    sizes=sorted(sk.keys(),reverse=True)[:4]
    enc_seg=tf.keras.Model(inputs=bb_seg.input,
        outputs=[bb_seg.get_layer(sk[s]).output for s in sizes]+[bb_seg.output],name='enc_seg')
    enc_seg.trainable=False
    fs=enc_seg(rgb); s1,s2,s3,s4,bn_seg=fs[0],fs[1],fs[2],fs[3],fs[4]
    print(f"SEG bn:{bn_seg.shape}")
    bb_cls=_bb(); sk_cls=_find_skips(bb_cls,sz)
    sizes_cls=sorted(sk_cls.keys(),reverse=True)[:4]
    enc_cls=tf.keras.Model(inputs=bb_cls.input,
        outputs=[bb_cls.get_layer(sk_cls[s]).output for s in sizes_cls]+[bb_cls.output],name='enc_cls')
    enc_cls.trainable=True
    fc=enc_cls(rgb); c_s2,c_s3,c_bn=fc[1],fc[2],fc[4]
    ao=_aspp(bn_seg,512,'aspp')
    d1=_dec(ao,s4,256,'d1',dr,True); d2=_dec(d1,s3,128,'d2',dr*.7,True)
    d3=_dec(d2,s2,64,'d3',dr*.5,False); d4=_dec(d3,s1,32,'d4',dr*.3,False)
    fin=layers.Activation('relu')(layers.BatchNormalization()(
        layers.Conv2D(32,3,padding='same',use_bias=False)(
        layers.UpSampling2D((2,2),interpolation='bilinear')(d4))))
    fin=layers.Activation('relu')(layers.BatchNormalization()(
        layers.Conv2D(16,3,padding='same',use_bias=False)(fin)))
    seg=layers.Activation('sigmoid',dtype='float32',name='seg')(layers.Conv2D(1,1,padding='same',dtype='float32')(fin))
    aux1=layers.Activation('sigmoid',dtype='float32',name='aux1')(layers.UpSampling2D((8,8),interpolation='bilinear')(
         layers.Conv2D(1,1,padding='same',dtype='float32')(d2)))
    aux2=layers.Activation('sigmoid',dtype='float32',name='aux2')(layers.UpSampling2D((4,4),interpolation='bilinear')(
         layers.Conv2D(1,1,padding='same',dtype='float32')(d3)))
    def _ms(x,f,name):
        g=layers.GlobalAveragePooling2D(name=f'cls_gap_{name}')(x)
        m=layers.GlobalMaxPooling2D(name=f'cls_gmp_{name}')(x)
        c=layers.Concatenate(name=f'cls_cc_{name}')([g,m])
        return layers.Dense(f,activation='relu',name=f'cls_p_{name}')(c)
    f2=_ms(c_s2,256,'s2'); f3=_ms(c_s3,256,'s3'); fb=_ms(c_bn,256,'bn')
    cf=layers.Concatenate(name='cls_ms')([f2,f3,fb])
    cf=layers.BatchNormalization(name='cls_ms_bn')(cf)
    cf=layers.Dropout(dr)(layers.Activation('relu')(layers.BatchNormalization()(layers.Dense(512,name='cls_d1')(cf))))
    cf=layers.Dropout(dr)(layers.Activation('relu')(layers.BatchNormalization()(layers.Dense(256,name='cls_d2')(cf))))
    cf=layers.Dropout(dr*.5)(layers.Activation('relu')(layers.BatchNormalization()(layers.Dense(128,name='cls_d3')(cf))))
    cls=layers.Activation('softmax',dtype='float32',name='cls')(layers.Dense(nc,dtype='float32',name='cls_out')(cf))
    m=models.Model(inputs=inp,outputs=[seg,aux1,aux2,cls],name='inner')
    m.enc_seg=enc_seg; m.enc_cls=enc_cls
    return m

#                                                                                                                                                                                        
# BUSHMODEL
#                                                                                                                                                                                        
class BushModel(keras.Model):
    def __init__(self,inner,**kw):
        super().__init__(**kw); self.inner=inner
        self.m=dict(
            loss   =keras.metrics.Mean(name='loss'),
            seg_l  =keras.metrics.Mean(name='seg_loss'),
            cls_l  =keras.metrics.Mean(name='cls_loss'),
            dice   =FDice(),
            fg_iou =FIoU(),
            cls_acc=keras.metrics.CategoricalAccuracy(name='cls_acc'),
        )
    @property
    def metrics(self): return list(self.m.values())
    def call(self,x,training=False): return self.inner(x,training=training)
    def _fwd(self,x,yt_s,yt_c,training):
        sp,a1,a2,cp=self.inner(x,training=training)
        sp=tf.clip_by_value(tf.cast(sp,tf.float32),0.,1.)
        cp=tf.clip_by_value(tf.cast(cp,tf.float32),1e-7,1.)
        sl=seg_loss(yt_s,sp); al1=_dice_loss(yt_s,a1); al2=_dice_loss(yt_s,a2)
        cl=cls_loss(yt_c,cp)
        tot=C['seg_w']*sl+C['seg_w']*0.3*al1+C['seg_w']*0.3*al2+C['cls_w']*cl
        return tot,sl,cl,sp,cp
    def train_step(self,data):
        x,(yt_s,yt_c)=data
        with tf.GradientTape() as tape:
            tot,sl,cl,sp,cp=self._fwd(x,yt_s,yt_c,training=True)
        grads=tape.gradient(tot,self.trainable_variables)
        self.optimizer.apply_gradients(
            [(g,v) for g,v in zip(grads,self.trainable_variables) if g is not None])
        self.m['loss'].update_state(tot); self.m['seg_l'].update_state(sl)
        self.m['cls_l'].update_state(cl); self.m['dice'].update_state(yt_s,sp)
        self.m['fg_iou'].update_state(yt_s,sp); self.m['cls_acc'].update_state(yt_c,cp)
        return {k:v.result() for k,v in self.m.items()}
    def test_step(self,data):
        x,(yt_s,yt_c)=data
        # training=False: inference mode BN -- val_dice real, checkpoint valid at eval
        tot,sl,cl,sp,cp=self._fwd(x,yt_s,yt_c,training=False)
        self.m['loss'].update_state(tot); self.m['seg_l'].update_state(sl)
        self.m['cls_l'].update_state(cl); self.m['dice'].update_state(yt_s,sp)
        self.m['fg_iou'].update_state(yt_s,sp); self.m['cls_acc'].update_state(yt_c,cp)
        return {k:v.result() for k,v in self.m.items()}

print("Building model...")
inner=build_inner(C['sz'][0],C['nc'],C['dr'])
model=BushModel(inner,name='BushModel')
print(f"Params: {inner.count_params():,}")

#                                                                                                                                                                                        
# DATA
#                                                                                                                                                                                        
def _imread(path,sz):
    img=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img=cv2.resize(img,sz).astype(np.float32)/255.
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    img=clahe.apply((img*255).astype(np.uint8)).astype(np.float32)/255.
    return np.expand_dims(img,-1)

def load_seg(idir,mdir,sz):
    print(f"  {idir}")
    files=sorted(set(f for ext in ['*.jpg','*.jpeg','*.png'] for f in glob(os.path.join(idir,ext))))
    tm={'gl':0,'me':1,'pi':2}; imgs,masks,labels,sk=[],[],[],0
    for p in tqdm(files,desc='    load',leave=False):
        name=os.path.basename(p); parts=name.split('_')
        code=next((x for x in parts if x in tm),None)
        if code is None: sk+=1; continue
        stem=os.path.splitext(name)[0]
        mp=next((os.path.join(mdir,stem+e) for e in ['.png','.jpg','.tif']
                 if os.path.exists(os.path.join(mdir,stem+e))),None)
        if mp is None: sk+=1; continue
        img=_imread(p,sz)
        if img is None: sk+=1; continue
        msk=cv2.imread(mp,cv2.IMREAD_GRAYSCALE)
        if msk is None: sk+=1; continue
        msk=cv2.resize(msk,sz,interpolation=cv2.INTER_NEAREST)
        imgs.append(img)
        masks.append(np.expand_dims((msk>127).astype(np.float32),-1))
        labels.append(tm[code])
    print(f"    ok={len(imgs)} skip={sk}")
    return np.array(imgs),np.array(masks),np.array(labels)

def load_nt(base,sz):
    for d in ['no_tumor','notumor']:
        nt=os.path.join(base,d)
        if os.path.isdir(nt): break
    else: return np.array([]),np.array([])
    files=sorted(set(f for ext in ['*.jpg','*.jpeg','*.png'] for f in glob(os.path.join(nt,ext))))
    imgs,lbls=[],[]
    for p in tqdm(files,desc='    nt',leave=False):
        img=_imread(p,sz)
        if img is None: continue
        imgs.append(img); lbls.append(3)
    print(f"    no_tumor={len(imgs)}")
    return np.array(imgs),np.array(lbls)

print("Loading data...")
sz=C['sz']
Xst,yst,yct=load_seg(P['seg_tr_img'],P['seg_tr_mask'],sz)
Xnt,ynt=load_nt(P['cls_train'],sz)
def _e(): return np.zeros((0,*sz,1),np.float32)
if len(Xnt)==0: Xnt,ynt=_e(),np.zeros((0,),np.int64)
Xtr=np.concatenate([Xst,Xnt])
ystr=np.concatenate([yst,np.zeros((len(Xnt),*sz,1),np.float32)])
yctr=np.concatenate([yct,ynt]).astype(np.int64)
print(f"Raw train={len(Xtr)}")
for i,n in enumerate(CLASS_NAMES): c=(yctr==i).sum(); print(f"  {n}: {c} ({c/len(yctr)*100:.1f}%)")
idx=np.where(yctr==0)[0]; f=C['glioma_os']-1
Xtr=np.concatenate([Xtr,np.repeat(Xtr[idx],f,axis=0)])
ystr=np.concatenate([ystr,np.repeat(ystr[idx],f,axis=0)])
yctr=np.concatenate([yctr,np.repeat(yctr[idx],f,axis=0)])
print(f"After Glioma {C['glioma_os']}x: {len(Xtr)}")
ytrc=keras.utils.to_categorical(yctr,C['nc'])
Xtr,Xval,ystr,ysval,ytrc,yvalc=train_test_split(
    Xtr,ystr,ytrc,test_size=0.15,stratify=yctr,random_state=40)
ycval=np.argmax(yvalc,axis=1)   # keep int labels for confusion matrix
print(f"Train={len(Xtr)} Val={len(Xval)}")

#                                                                                                                                                                                        
# DATASETS
#                                                                                                                                                                                        
def _aug(img,msk,lbl):
    fh=tf.random.uniform(())>0.5
    img=tf.cond(fh,lambda:tf.image.flip_left_right(img),lambda:img)
    msk=tf.cond(fh,lambda:tf.image.flip_left_right(msk),lambda:msk)
    fv=tf.random.uniform(())>0.5
    img=tf.cond(fv,lambda:tf.image.flip_up_down(img),lambda:img)
    msk=tf.cond(fv,lambda:tf.image.flip_up_down(msk),lambda:msk)
    k=tf.random.uniform((),0,4,dtype=tf.int32)
    img=tf.image.rot90(img,k); msk=tf.image.rot90(msk,k)
    img=tf.image.random_brightness(img,0.2)
    img=tf.image.random_contrast(img,0.75,1.25)
    img=tf.clip_by_value(img,0.,1.)
    noise=tf.random.normal(tf.shape(img),stddev=0.025)
    img=tf.cond(tf.random.uniform(())>0.65,lambda:tf.clip_by_value(img+noise,0.,1.),lambda:img)
    ih=tf.shape(img)[0]; iw=tf.shape(img)[1]
    ph=tf.random.uniform((),32,81,dtype=tf.int32); pw=tf.random.uniform((),32,81,dtype=tf.int32)
    y0=tf.random.uniform((),0,tf.maximum(ih-ph,1),dtype=tf.int32)
    x0=tf.random.uniform((),0,tf.maximum(iw-pw,1),dtype=tf.int32)
    ri=tf.cast(tf.logical_and(tf.range(ih)>=y0,tf.range(ih)<y0+ph),tf.float32)
    ci=tf.cast(tf.logical_and(tf.range(iw)>=x0,tf.range(iw)<x0+pw),tf.float32)
    patch=tf.reshape(ri,[-1,1,1])*tf.reshape(ci,[1,-1,1])
    img=tf.cond(tf.random.uniform(())>0.5,lambda:img*(1.-patch),lambda:img)
    return img,msk,lbl

def _ds(X,ys,yc,batch,shuffle,aug):
    with tf.device('/CPU:0'):
        ds=tf.data.Dataset.from_tensor_slices((X,ys,yc))
    if shuffle: ds=ds.shuffle(min(len(X),3000),seed=42)
    if aug: ds=ds.map(_aug,num_parallel_calls=tf.data.AUTOTUNE)
    ds=ds.map(lambda x,ys,yc:(x,(ys,yc)),num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

BV=C['b_val']
print("Building datasets...")
va=_ds(Xval,ysval,yvalc,BV,False,False)
tr1=_ds(Xtr,ystr,ytrc,C['b_tr1'],True,True)
tr2=_ds(Xtr,ystr,ytrc,C['b_tr2'],True,True)
tr3=_ds(Xtr,ystr,ytrc,C['b_tr3'],True,True)
print(f"tr1={len(tr1)} tr2={len(tr2)} tr3={len(tr3)} val={len(va)}(b={BV})")

#                                                                                                                                                                                        
# CALLBACKS
#                                                                                                                                                                                        
def _compile(lr):
    model.compile(optimizer=keras.optimizers.legacy.Adam(lr,clipnorm=1.0))
    model.make_train_function(force=True)
    tr=sum(K.count_params(w) for w in model.trainable_variables)
    print(f"  lr={lr:.1e} | trainable={tr:,}")

def _lr(v):
    try: model.optimizer.learning_rate.assign(v)
    except: pass

def _best(h,k):
    vals=[v for v in h.history.get(k,[]) if not np.isnan(v)]
    return max(vals,default=0.)

class WarmupCB(keras.callbacks.Callback):
    def __init__(self,wu,pk,mn=3e-5):
        super().__init__(); self.wu=wu; self.pk=pk; self.mn=mn
    def on_epoch_begin(self,ep,logs=None):
        _lr(self.mn+(self.pk-self.mn)*(ep+1)/self.wu if ep<self.wu else self.pk)

class CosineCB(keras.callbacks.Callback):
    def __init__(self,p2e,p3e,wu,pk,mn):
        super().__init__(); self.p2=p2e; self.p3=p3e; self.wu=wu; self.pk=pk; self.mn=mn
    def on_epoch_begin(self,ep,logs=None):
        loc=ep-self.p2
        if loc<self.wu: _lr(self.mn+(self.pk-self.mn)*(loc+1)/self.wu)
        else:
            prog=min(max((loc-self.wu)/max(self.p3-self.p2-self.wu,1),0.),1.)
            _lr(self.mn+0.5*(self.pk-self.mn)*(1+math.cos(math.pi*prog)))

class ReduceLRCB(keras.callbacks.Callback):
    def __init__(self,mon,pat,fac,mn):
        super().__init__(); self.mon=mon; self.pat=pat; self.fac=fac; self.mn=mn
        self.wait=0; self.best=-np.inf
    def on_epoch_end(self,ep,logs=None):
        v=logs.get(self.mon,None)
        if v is None or np.isnan(v): return
        if v>self.best: self.best=v; self.wait=0; return
        self.wait+=1
        if self.wait>=self.pat:
            try:
                cur=float(model.optimizer.learning_rate)
                _lr(max(cur*self.fac,self.mn))
                print(f"\n  ReduceLR->{max(cur*self.fac,self.mn):.2e}")
            except: pass
            self.wait=0

class SaveBestClsCB(keras.callbacks.Callback):
    def __init__(self,path):
        super().__init__(); self.path=path; self.best=-np.inf
    def on_epoch_end(self,ep,logs=None):
        v=logs.get('val_cls_acc',None)
        if v is None or np.isnan(v): return
        if v>self.best:
            self.best=v; model.inner.save_weights(self.path)
            print(f"  [CLS-CKPT] val_cls={v:.4f}")

class SaveBestDiceCB(keras.callbacks.Callback):
    def __init__(self,path):
        super().__init__(); self.path=path; self.best=-np.inf
    def on_epoch_end(self,ep,logs=None):
        v=logs.get('val_dice',None)
        if v is None or np.isnan(v): return
        if v>self.best:
            self.best=v; model.inner.save_weights(self.path)
            ca=logs.get('val_cls_acc',0.)
            print(f"  [DICE-CKPT] val_dice={v:.4f} val_cls={ca:.4f}")

class EarlyStopCB(keras.callbacks.Callback):
    def __init__(self,mon,pat):
        super().__init__(); self.mon=mon; self.pat=pat; self.best=-np.inf; self.wait=0
    def on_epoch_end(self,ep,logs=None):
        v=logs.get(self.mon,None)
        if v is None or np.isnan(v): return
        if v>self.best: self.best=v; self.wait=0; return
        self.wait+=1
        if self.wait>=self.pat:
            print(f"\n  EarlyStopping ep{ep+1}"); self.model.stop_training=True

cls_cb  = SaveBestClsCB(CLS_CKPT)
dice_cb = SaveBestDiceCB(DICE_CKPT)

#                                                                                                                                                                                        
# PHASE 1: seg frozen, cls trainable
#                                                                                                                                                                                        
print(f"\n{'='*60}")
print(f"PHASE 1: SEG FROZEN / CLS TRAINABLE  ep1-{C['p1_end']}  b_tr={C['b_tr1']} b_val={BV}")
print(f"{'='*60}")
model.inner.enc_seg.trainable=False
model.inner.enc_cls.trainable=True
_compile(C['lr1'])
h1=model.fit(tr1,validation_data=va,epochs=C['p1_end'],callbacks=[
    WarmupCB(C['wu1'],C['lr1']),
    ReduceLRCB('val_cls_acc',C['lr_pat'],C['lr_fac'],C['min_lr']),
    cls_cb,
    keras.callbacks.CSVLogger(P['out']+'/log_p1_seed40.csv'),
],verbose=1)
p1d=_best(h1,'val_dice'); p1i=_best(h1,'val_fg_iou'); p1c=_best(h1,'val_cls_acc')
print(f"P1: dice={p1d*100:.2f}%  iou={p1i*100:.2f}%  cls={p1c*100:.2f}%")

#                                                                                                                                                                                        
# PHASE 2: top-50% seg unfrozen, cls trainable
#                                                                                                                                                                                        
print(f"\n{'='*60}")
print(f"PHASE 2: TOP-50% SEG / CLS TRAINABLE  ep{C['p1_end']+1}-{C['p2_end']}  b_tr={C['b_tr2']} b_val={BV}")
print(f"{'='*60}")
n=len(model.inner.enc_seg.layers)
for l in model.inner.enc_seg.layers[n//2:]: l.trainable=True
model.inner.enc_cls.trainable=True
_compile(C['lr2'])
h2=model.fit(tr2,validation_data=va,epochs=C['p2_end'],initial_epoch=C['p1_end'],callbacks=[
    ReduceLRCB('val_dice',C['lr_pat'],C['lr_fac'],C['min_lr']),
    cls_cb,
    keras.callbacks.CSVLogger(P['out']+'/log_p2_seed40.csv'),
],verbose=1)
p2d=_best(h2,'val_dice'); p2i=_best(h2,'val_fg_iou'); p2c=_best(h2,'val_cls_acc')
print(f"P2: dice={p2d*100:.2f}%  iou={p2i*100:.2f}%  cls={p2c*100:.2f}%")
print(f"Best cls checkpoint: {CLS_CKPT}")

#                                                                                                                                                                                        
# PHASE 3: full seg encoder, cls encoder FROZEN
# Identical to train_p3.py:
#   enc_cls.trainable=False      cls locked at P2 best
#   b_tr3=4 (same as P2)        BN stable     val_dice real numbers     checkpoint saves
#                                                                                                                                                                                        
print(f"\n{'='*60}")
print(f"PHASE 3: FULL SEG / CLS FROZEN  ep{C['p2_end']+1}-{C['p3_end']}  b_tr={C['b_tr3']} b_val={BV}")
print(f"  enc_cls FROZEN     cls locked at {p2c*100:.2f}%")
print(f"  b_tr3=4 (same as P2)     BN stable     val_dice real numbers")
print(f"{'='*60}")
model.inner.enc_seg.trainable=True
model.inner.enc_cls.trainable=False   # FROZEN: same as train_p3.py
_compile(C['lr3'])
h3=model.fit(tr3,validation_data=va,epochs=C['p3_end'],initial_epoch=C['p2_end'],callbacks=[
    CosineCB(C['p2_end'],C['p3_end'],C['wu3'],C['lr3'],C['min_lr']),
    dice_cb,
    ReduceLRCB('val_dice',C['lr_pat'],C['lr_fac'],C['min_lr']),
    EarlyStopCB('val_dice',C['es_pat']),
    keras.callbacks.CSVLogger(P['out']+'/log_p3_seed40.csv'),
],verbose=1)
p3d=_best(h3,'val_dice'); p3i=_best(h3,'val_fg_iou'); p3c=_best(h3,'val_cls_acc')

if not os.path.exists(DICE_CKPT):
    model.inner.save_weights(DICE_CKPT)
    print(f"Fallback P3 weights saved: {DICE_CKPT}")

print(f"\n{'='*60}\nTRAINING SUMMARY\n{'='*60}")
print(f"  P1: dice={p1d*100:.2f}%  iou={p1i*100:.2f}%  cls={p1c*100:.2f}%")
print(f"  P2: dice={p2d*100:.2f}%  iou={p2i*100:.2f}%  cls={p2c*100:.2f}%")
print(f"  P3: dice={p3d*100:.2f}%  iou={p3i*100:.2f}%  cls={p3c*100:.2f}%")

#                                                                                                                                                                                        
# AUTO-MERGE: P3 seg + P2 cls (same model object     no name collision)
#                                                                                                                                                                                        
print(f"\n{'='*60}\nAUTO-MERGE: P3 seg + P2 cls\n{'='*60}")
cls_pfx=('enc_cls','cls_')

inner.load_weights(DICE_CKPT)
seg_w={l.name:l.get_weights() for l in inner.layers
       if not any(l.name.startswith(p) for p in cls_pfx) and l.get_weights()}

inner.load_weights(CLS_CKPT)
cls_w={l.name:l.get_weights() for l in inner.layers
       if any(l.name.startswith(p) for p in cls_pfx) and l.get_weights()}

for l in inner.layers:
    if l.name in seg_w: l.set_weights(seg_w[l.name])
for l in inner.layers:
    if l.name in cls_w: l.set_weights(cls_w[l.name])

inner.save_weights(MERGED_CKPT)
print(f"Merged: {len(seg_w)} seg + {len(cls_w)} cls layers     {MERGED_CKPT}")

#                                                                                                                                                                                        
# TRAINING CURVES
#                                                                                                                                                                                        
print("\nPlotting training curves...")
logs=[]
for ph,fname in [('P1','log_p1_seed40.csv'),('P2','log_p2_seed40.csv'),('P3','log_p3_seed40.csv')]:
    path=P['out']+'/'+fname
    if os.path.exists(path):
        df=pd.read_csv(path); df['phase']=ph; logs.append(df)

if logs:
    df_all=pd.concat(logs,ignore_index=True).reset_index(drop=True)
    x=np.arange(len(df_all))
    p1e=len(df_all[df_all.phase=='P1']); p2e=p1e+len(df_all[df_all.phase=='P2'])

    fig,axes=plt.subplots(2,3,figsize=(18,10))
    fig.suptitle('BushModel v10     Training History (P1   P2   P3)',fontsize=14,fontweight='bold')

    panels=[
        ('dice',    'val_dice',    'Dice Coefficient', axes[0,0], 0.93),
        ('fg_iou',  'val_fg_iou',  'FG-IoU',           axes[0,1], 0.88),
        ('cls_acc', 'val_cls_acc', 'Classification Acc',axes[0,2], 0.997),
        ('seg_loss','val_seg_loss','Seg Loss',          axes[1,0], None),
        ('cls_loss','val_cls_loss','Cls Loss',          axes[1,1], None),
        ('loss',    'val_loss',    'Total Loss',        axes[1,2], None),
    ]
    for tr_col,val_col,title,ax,tgt in panels:
        if tr_col in df_all:
            ax.plot(x,pd.to_numeric(df_all[tr_col],errors='coerce'),
                    label='Train',color='steelblue',lw=1.5)
        if val_col in df_all:
            ax.plot(x,pd.to_numeric(df_all[val_col],errors='coerce'),
                    label='Val',color='darkorange',lw=1.5,alpha=0.85)
        ax.axvline(x=p1e,color='gray',ls='--',alpha=0.6,lw=1.2,label='P1   P2')
        ax.axvline(x=p2e,color='gray',ls=':',alpha=0.6,lw=1.2,label='P2   P3')
        if tgt:
            ax.axhline(y=tgt,color='green',ls='--',alpha=0.4,label=f'Target {tgt*100:.1f}%')
        ax.set_title(title,fontweight='bold'); ax.set_xlabel('Epoch')
        ax.legend(fontsize=7); ax.grid(True,alpha=0.3)

    plt.tight_layout()
    plt.savefig(P['out']+'/training_curves_seed40.png',dpi=150)
    plt.close()
    print(f"Training curves saved     {P['out']}/training_curves_seed40.png")

#                                                                                                                                                                                        
# CONFUSION MATRIX (val set, merged weights, training=False)
#                                                                                                                                                                                        
print("\nGenerating confusion matrix on val set...")
inner.trainable=False

# Predict val set in batches of 8
val_preds=[]
for i in range(0,len(Xval),8):
    batch=Xval[i:i+8].astype(np.float32)
    out=inner(batch,training=False)
    val_preds.append(np.argmax(out[3].numpy(),axis=1))
val_preds=np.concatenate(val_preds)

# Confusion matrix
cm=confusion_matrix(ycval,val_preds)
val_acc=float(np.mean(ycval==val_preds))

fig,ax=plt.subplots(figsize=(8,6))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',
            xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax)
ax.set_xlabel('Predicted',fontweight='bold')
ax.set_ylabel('True',fontweight='bold')
ax.set_title(
    f'BushModel v10     Val Confusion Matrix\n'
    f'Dice={p3d*100:.2f}%  IoU={p3i*100:.2f}%  '
    f'Cls={val_acc*100:.2f}%  (P3 val)',
    fontweight='bold',fontsize=10)
plt.tight_layout()
plt.savefig(P['out']+'/confusion_seed40.png',dpi=150)
plt.close()
print(f"Confusion matrix saved     {P['out']}/confusion_seed40.png")

print(f"\n{classification_report(ycval,val_preds,target_names=CLASS_NAMES,digits=4)}")

with open(P['out']+'/results_seed40.txt','w') as f:
    f.write(f"BushModel v10\n")
    f.write(f"P1: dice={p1d*100:.2f}% iou={p1i*100:.2f}% cls={p1c*100:.2f}%\n")
    f.write(f"P2: dice={p2d*100:.2f}% iou={p2i*100:.2f}% cls={p2c*100:.2f}%\n")
    f.write(f"P3: dice={p3d*100:.2f}% iou={p3i*100:.2f}% cls={p3c*100:.2f}%\n")
    f.write(f"Val cls acc (merged): {val_acc*100:.2f}%\n")

print(f"\nAll outputs saved     {P['out']}")
print("DONE")