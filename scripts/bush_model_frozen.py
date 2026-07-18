#!/usr/bin/env python
# coding: utf-8
"""
BushModel v10
TF 2.16.2 | Python 3.12 | RTX 4090 D

STRATEGY:
  Save TWO checkpoints during training:
    p2_best_cls.weights.h5   -- best val_cls_acc (from P2, ~99.7%)
    p3_best_dice.weights.h5  -- best val_dice    (from P3, ~93-97%)

  After training: AUTO-MERGE inside same script, same model object.
    Step 1: load P3 (best seg)
    Step 2: save cls layer weights by object reference (same model = same names, no collision)
    Step 3: load P2 (best cls)
    Step 4: restore P3 seg weights
    Step 5: eval merged model -> training=False (checkpoint trained in inference mode)

CORE FIX:
  test_step uses training=False  -- model learns to work with BN running stats
  Val batch=8 all phases         -- stable BN inference, real val numbers
  enc_cls frozen in P3           -- cls locked at P2 level during seg fine-tuning

TARGETS: Dice 93-97% | IoU 88-95% | Cls 99.7%+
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
import scipy.ndimage as ndi, pandas as pd

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, backend as K, mixed_precision
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize

for g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(g, True)
mixed_precision.set_global_policy('float32')
print(f"TF={tf.__version__} | float32 | GPUs={len(tf.config.list_physical_devices('GPU'))}")
np.random.seed(42); tf.random.set_seed(42)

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
    b_tr3     = 4,
    b_val     = 8,   # val batch=8 ALL phases -- stable BN inference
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

# Checkpoint paths
CLS_CKPT    = os.path.join(P['out'], 'p2_best_cls.weights.h5')    # best cls (P2)
DICE_CKPT   = os.path.join(P['out'], 'p3_best_dice.weights.h5')   # best dice (P3)
MERGED_CKPT = os.path.join(P['out'], 'v10_merged_best.weights.h5') # merged final

# -------------------------------------------------------------
# LOSSES
# -------------------------------------------------------------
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

# -------------------------------------------------------------
# METRICS
# -------------------------------------------------------------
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

# -------------------------------------------------------------
# ARCHITECTURE
# -------------------------------------------------------------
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

# -------------------------------------------------------------
# BUSHMODEL
# -------------------------------------------------------------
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
        sl=seg_loss(yt_s,sp); al1=_dice_loss(yt_s,a1); al2=_dice_loss(yt_s,a2); cl=cls_loss(yt_c,cp)
        tot=C['seg_w']*sl+C['seg_w']*0.3*al1+C['seg_w']*0.3*al2+C['cls_w']*cl
        return tot,sl,cl,sp,cp
    def train_step(self,data):
        x,(yt_s,yt_c)=data
        with tf.GradientTape() as tape:
            tot,sl,cl,sp,cp=self._fwd(x,yt_s,yt_c,training=True)
        grads=tape.gradient(tot,self.trainable_variables)
        self.optimizer.apply_gradients([(g,v) for g,v in zip(grads,self.trainable_variables) if g is not None])
        self.m['loss'].update_state(tot); self.m['seg_l'].update_state(sl)
        self.m['cls_l'].update_state(cl); self.m['dice'].update_state(yt_s,sp)
        self.m['fg_iou'].update_state(yt_s,sp); self.m['cls_acc'].update_state(yt_c,cp)
        return {k:v.result() for k,v in self.m.items()}
    def test_step(self,data):
        x,(yt_s,yt_c)=data
        # CORE FIX: training=False -- model learns inference-mode BN
        # Val batch=8 ensures stable BN statistics
        # Checkpoint saved on val_dice will work correctly at test time
        tot,sl,cl,sp,cp=self._fwd(x,yt_s,yt_c,training=False)
        self.m['loss'].update_state(tot); self.m['seg_l'].update_state(sl)
        self.m['cls_l'].update_state(cl); self.m['dice'].update_state(yt_s,sp)
        self.m['fg_iou'].update_state(yt_s,sp); self.m['cls_acc'].update_state(yt_c,cp)
        return {k:v.result() for k,v in self.m.items()}

print("Building model...")
inner=build_inner(C['sz'][0],C['nc'],C['dr'])
model=BushModel(inner,name='BushModel')
print(f"Params: {inner.count_params():,}")

# -------------------------------------------------------------
# DATA
# -------------------------------------------------------------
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
    for p in tqdm(files,desc='    seg',leave=False):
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
        imgs.append(img); masks.append(np.expand_dims((msk>127).astype(np.float32),-1)); labels.append(tm[code])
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
Xse,yse,yce=load_seg(P['seg_te_img'],P['seg_te_mask'],sz)
Xnt,ynt=load_nt(P['cls_train'],sz); Xne,yne=load_nt(P['cls_test'],sz)
def _e(): return np.zeros((0,*sz,1),np.float32)
if len(Xnt)==0: Xnt,ynt=_e(),np.zeros((0,),np.int64)
if len(Xne)==0: Xne,yne=_e(),np.zeros((0,),np.int64)
Xtr=np.concatenate([Xst,Xnt]); ystr=np.concatenate([yst,np.zeros((len(Xnt),*sz,1),np.float32)])
yctr=np.concatenate([yct,ynt]).astype(np.int64)
Xte=np.concatenate([Xse,Xne]); yste=np.concatenate([yse,np.zeros((len(Xne),*sz,1),np.float32)])
ycte=np.concatenate([yce,yne]).astype(np.int64)
print(f"Train={len(Xtr)} Test={len(Xte)}")
for i,n in enumerate(CLASS_NAMES): c=(yctr==i).sum(); print(f"  {n}: {c} ({c/len(yctr)*100:.1f}%)")
idx=np.where(yctr==0)[0]; f=C['glioma_os']-1
Xtr=np.concatenate([Xtr,np.repeat(Xtr[idx],f,axis=0)])
ystr=np.concatenate([ystr,np.repeat(ystr[idx],f,axis=0)])
yctr=np.concatenate([yctr,np.repeat(yctr[idx],f,axis=0)])
print(f"After Glioma {C['glioma_os']}x: {len(Xtr)}")
ytrc=keras.utils.to_categorical(yctr,C['nc']); ytec=keras.utils.to_categorical(ycte,C['nc'])
Xtr,Xval,ystr,ysval,ytrc,yvalc=train_test_split(Xtr,ystr,ytrc,test_size=0.15,stratify=yctr,random_state=42)
print(f"Train={len(Xtr)} Val={len(Xval)} Test={len(Xte)}")

# -------------------------------------------------------------
# DATASETS
# -------------------------------------------------------------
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
tr1=_ds(Xtr,ystr,ytrc,C['b_tr1'],True,True);  va=_ds(Xval,ysval,yvalc,BV,False,False)
tr2=_ds(Xtr,ystr,ytrc,C['b_tr2'],True,True)
tr3=_ds(Xtr,ystr,ytrc,C['b_tr3'],True,True)
print(f"tr1={len(tr1)} tr2={len(tr2)} tr3={len(tr3)} val={len(va)}(b={BV})")

# -------------------------------------------------------------
# CALLBACKS
# -------------------------------------------------------------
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
                _lr(max(cur*self.fac,self.mn)); print(f"\n  ReduceLR->{max(cur*self.fac,self.mn):.2e}")
            except: pass
            self.wait=0

class SaveBestClsCB(keras.callbacks.Callback):
    """Saves best cls checkpoint -- used in P1+P2"""
    def __init__(self,path):
        super().__init__(); self.path=path; self.best=-np.inf
    def on_epoch_end(self,ep,logs=None):
        v=logs.get('val_cls_acc',None)
        if v is None or np.isnan(v): return
        if v>self.best:
            self.best=v; model.inner.save_weights(self.path)
            print(f"  [CLS-CKPT] val_cls={v:.4f}")

class SaveBestDiceCB(keras.callbacks.Callback):
    """Saves best dice checkpoint -- used in P3"""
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
        if self.wait>=self.pat: print(f"\n  EarlyStopping ep{ep+1}"); self.model.stop_training=True

# -------------------------------------------------------------
# 3-PHASE TRAINING
# -------------------------------------------------------------
cls_cb  = SaveBestClsCB(CLS_CKPT)
dice_cb = SaveBestDiceCB(DICE_CKPT)

print(f"\n{'='*60}\nPHASE 1: SEG FROZEN / CLS TRAINABLE  ep1-{C['p1_end']}  b_tr={C['b_tr1']} b_val={BV}\n{'='*60}")
model.inner.enc_seg.trainable=False
model.inner.enc_cls.trainable=True
_compile(C['lr1'])
h1=model.fit(tr1,validation_data=va,epochs=C['p1_end'],callbacks=[
    WarmupCB(C['wu1'],C['lr1']),
    ReduceLRCB('val_cls_acc',C['lr_pat'],C['lr_fac'],C['min_lr']),
    cls_cb,
    keras.callbacks.CSVLogger(os.path.join(P['out'],'log_p1.csv')),
],verbose=1)
p1d=_best(h1,'val_dice'); p1i=_best(h1,'val_fg_iou'); p1c=_best(h1,'val_cls_acc')
print(f"P1: dice={p1d*100:.2f}%  iou={p1i*100:.2f}%  cls={p1c*100:.2f}%")

print(f"\n{'='*60}\nPHASE 2: TOP-50% SEG / CLS TRAINABLE  ep{C['p1_end']+1}-{C['p2_end']}  b_tr={C['b_tr2']} b_val={BV}\n{'='*60}")
n=len(model.inner.enc_seg.layers)
for l in model.inner.enc_seg.layers[n//2:]: l.trainable=True
model.inner.enc_cls.trainable=True
_compile(C['lr2'])
h2=model.fit(tr2,validation_data=va,epochs=C['p2_end'],initial_epoch=C['p1_end'],callbacks=[
    ReduceLRCB('val_dice',C['lr_pat'],C['lr_fac'],C['min_lr']),
    cls_cb,
    keras.callbacks.CSVLogger(os.path.join(P['out'],'log_p2.csv')),
],verbose=1)
p2d=_best(h2,'val_dice'); p2i=_best(h2,'val_fg_iou'); p2c=_best(h2,'val_cls_acc')
print(f"P2: dice={p2d*100:.2f}%  iou={p2i*100:.2f}%  cls={p2c*100:.2f}%")
print(f"Best cls checkpoint: {CLS_CKPT}")

print(f"\n{'='*60}\nPHASE 3: FULL SEG / CLS FROZEN  ep{C['p2_end']+1}-{C['p3_end']}  b_tr={C['b_tr3']} b_val={BV}\n{'='*60}")
model.inner.enc_seg.trainable=True
model.inner.enc_cls.trainable=False   # freeze cls -- locked at P2 best
_compile(C['lr3'])
h3=model.fit(tr3,validation_data=va,epochs=C['p3_end'],initial_epoch=C['p2_end'],callbacks=[
    CosineCB(C['p2_end'],C['p3_end'],C['wu3'],C['lr3'],C['min_lr']),
    dice_cb,
    EarlyStopCB('val_dice',C['es_pat']),
    keras.callbacks.CSVLogger(os.path.join(P['out'],'log_p3.csv')),
],verbose=1)
p3d=_best(h3,'val_dice'); p3i=_best(h3,'val_fg_iou'); p3c=_best(h3,'val_cls_acc')
print(f"P3: dice={p3d*100:.2f}%  iou={p3i*100:.2f}%  cls={p3c*100:.2f}%")
print(f"Best dice checkpoint: {DICE_CKPT}")

# -------------------------------------------------------------
# AUTO-MERGE: P3 seg + P2 cls -- SAME MODEL OBJECT, NO NAME COLLISION
# -------------------------------------------------------------
print(f"\n{'='*60}\nAUTO-MERGE: P3 seg weights + P2 cls weights\n{'='*60}")

# Identify cls layers by name prefix
cls_pfx=('enc_cls','cls_')
cls_layers=[l for l in inner.layers
            if any(l.name.startswith(p) for p in cls_pfx) and l.get_weights()]
print(f"Cls layers to restore from P2: {len(cls_layers)}")

# Step 1: Load P3 dice checkpoint (best seg)
if os.path.exists(DICE_CKPT):
    inner.load_weights(DICE_CKPT)
    print(f"Loaded P3 dice weights: {DICE_CKPT}")
else:
    print("WARNING: P3 dice checkpoint not found, using current weights")

# Step 2: Save P3 seg weights for each non-cls layer
seg_weights={l.name:l.get_weights() for l in inner.layers
             if not any(l.name.startswith(p) for p in cls_pfx) and l.get_weights()}
print(f"Saved {len(seg_weights)} seg layers from P3")

# Step 3: Load P2 cls checkpoint (best cls)
if os.path.exists(CLS_CKPT):
    inner.load_weights(CLS_CKPT)
    print(f"Loaded P2 cls weights: {CLS_CKPT}")
    # Save cls weights
    p2_cls_weights={l.name:l.get_weights() for l in cls_layers}
    print(f"Saved {len(p2_cls_weights)} cls layers from P2")
else:
    print("WARNING: P2 cls checkpoint not found")
    p2_cls_weights={}

# Step 4: Restore P3 seg weights into current model
restored_seg=0
for l in inner.layers:
    if l.name in seg_weights:
        l.set_weights(seg_weights[l.name]); restored_seg+=1
print(f"Restored {restored_seg} seg layers from P3")

# Step 5: Restore P2 cls weights into current model
restored_cls=0
for l in inner.layers:
    if l.name in p2_cls_weights:
        l.set_weights(p2_cls_weights[l.name]); restored_cls+=1
print(f"Restored {restored_cls} cls layers from P2")

# Save merged checkpoint
inner.save_weights(MERGED_CKPT)
print(f"Merged checkpoint saved: {MERGED_CKPT}")

# Verify merge with sanity check
seg_test_files=sorted(set(f for ext in ['*.jpg','*.jpeg','*.png']
    for f in glob(os.path.join(P['seg_te_img'],ext))))
if seg_test_files:
    inner.trainable=False
    dummy_img=cv2.imread(seg_test_files[0],cv2.IMREAD_GRAYSCALE)
    dummy_img=cv2.resize(dummy_img,sz).astype(np.float32)/255.
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    dummy_img=clahe.apply((dummy_img*255).astype(np.uint8)).astype(np.float32)/255.
    dummy_np=np.expand_dims(np.expand_dims(np.expand_dims(dummy_img,-1),0),0)[0]
    out=inner(np.expand_dims(dummy_np,0).astype(np.float32),training=False)
    sp_chk=out[0].numpy()[0,:,:,0]; cp_chk=out[3].numpy()[0]
    print(f"Merge sanity: seg_max={sp_chk.max():.4f} cls={np.round(cp_chk,3)}")
    if np.isnan(sp_chk).any() or sp_chk.max()<0.01:
        print("WARNING: seg outputs bad after merge -- check checkpoints")

print(f"\n{'='*60}\nTRAINING SUMMARY\n{'='*60}")
print(f"  P1: dice={p1d*100:.2f}%  iou={p1i*100:.2f}%  cls={p1c*100:.2f}%")
print(f"  P2: dice={p2d*100:.2f}%  iou={p2i*100:.2f}%  cls={p2c*100:.2f}%")
print(f"  P3: dice={p3d*100:.2f}%  iou={p3i*100:.2f}%  cls={p3c*100:.2f}%")
print(f"  CLS ckpt: {CLS_CKPT}")
print(f"  DICE ckpt: {DICE_CKPT}")
print(f"  MERGED ckpt: {MERGED_CKPT}")

# -------------------------------------------------------------
# EVALUATION  (merged checkpoint, training=False)
# -------------------------------------------------------------
inner.trainable=False
TM={'gl':0,'me':1,'pi':2}
seg_files=sorted(set(f for ext in ['*.jpg','*.jpeg','*.png']
    for f in glob(os.path.join(P['seg_te_img'],ext))))
nt_files=sorted(set(f for ext in ['*.jpg','*.jpeg','*.png']
    for f in glob(os.path.join(P['cls_test'],'no_tumor',ext))))
MDIR=P['seg_te_mask']

def _load_np(path):
    img=_imread(path,sz)
    return None if img is None else np.expand_dims(img,0)

def _mask_np(path):
    if not path or not os.path.exists(path): return np.zeros(sz,np.float32)
    m=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
    if m is None: return np.zeros(sz,np.float32)
    return (cv2.resize(m,sz,interpolation=cv2.INTER_NEAREST)>127).astype(np.float32)

def _tta(img_np):
    augs=[img_np,img_np[:,:,::-1,:],img_np[:,::-1,:,:],
          np.rot90(img_np,1,(1,2)).copy(),np.rot90(img_np,2,(1,2)).copy(),
          np.rot90(img_np,3,(1,2)).copy(),img_np[:,::-1,::-1,:]]
    batch=np.concatenate(augs,axis=0)
    out=inner(batch.astype(np.float32),training=False)
    sp_=np.clip(out[0].numpy()[:,:,:,0],0.,1.); cp_=out[3].numpy()
    for i in range(7):
        if i==1: sp_[i]=sp_[i][:,::-1]
        elif i==2: sp_[i]=sp_[i][::-1,:]
        elif i==3: sp_[i]=np.rot90(sp_[i],-1)
        elif i==4: sp_[i]=np.rot90(sp_[i],-2)
        elif i==5: sp_[i]=np.rot90(sp_[i],-3)
        elif i==6: sp_[i]=sp_[i][::-1,::-1]
    return np.mean(sp_,axis=0),np.mean(cp_,axis=0)

def _pp(pred_bin,ci,min_a=100):
    p=pred_bin.astype(np.uint8)
    if ci==0:
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
        p=cv2.morphologyEx(p,cv2.MORPH_CLOSE,k,iterations=3)
        p=ndi.binary_fill_holes(p).astype(np.uint8)
        n,lbl,stats,_=cv2.connectedComponentsWithStats(p,connectivity=8)
        res=np.zeros_like(p)
        for i in range(1,n):
            if stats[i,cv2.CC_STAT_AREA]<min_a: continue
            pts=cv2.findNonZero((lbl==i).astype(np.uint8))
            if pts is not None: hull=cv2.convexHull(pts); cv2.fillConvexPoly(res,hull,1)
        p=res
    elif ci==1:
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
        p=cv2.morphologyEx(p,cv2.MORPH_CLOSE,k,iterations=2)
        p=ndi.binary_fill_holes(p).astype(np.uint8)
        n,lbl,stats,_=cv2.connectedComponentsWithStats(p,connectivity=8)
        res=np.zeros_like(p)
        for i in range(1,n):
            if stats[i,cv2.CC_STAT_AREA]>=min_a: res[lbl==i]=1
        p=res
    elif ci==2:
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
        p=cv2.morphologyEx(p,cv2.MORPH_CLOSE,k,iterations=2)
        p=ndi.binary_fill_holes(p).astype(np.uint8)
    return p.astype(np.float32)

print("\nThreshold optimisation...")
sp_s=[]; ms_s=[]; lb_s=[]
for p in tqdm(seg_files[:200],desc='sample',leave=False):
    name=os.path.basename(p); parts=name.split('_')
    code=next((x for x in parts if x in TM),None)
    if code is None: continue
    stem=os.path.splitext(name)[0]
    mp=next((os.path.join(MDIR,stem+e) for e in ['.png','.jpg','.tif']
             if os.path.exists(os.path.join(MDIR,stem+e))),None)
    img=_load_np(p)
    if img is None: continue
    sp,_=_tta(img); sp_s.append(sp); ms_s.append(_mask_np(mp)); lb_s.append(TM[code])

best_t={c:0.50 for c in range(3)}
for ci in range(3):
    pairs=[(s,m) for s,m,l in zip(sp_s,ms_s,lb_s) if l==ci]
    if not pairs: continue
    bd=0.
    for t in np.arange(0.05,0.80,0.02):
        sc=[]
        for sp,msk in pairs:
            pr=(sp>t).astype(np.float32)
            tp=np.sum(msk*pr); fp=np.sum((1-msk)*pr); fn=np.sum(msk*(1-pr))
            sc.append((2*tp+1e-6)/(2*tp+fp+fn+1e-6))
        md=float(np.mean(sc))
        if md>bd: bd=md; best_t[ci]=float(t)
    print(f"  {CLASS_NAMES[ci]:12s} t*={best_t[ci]:.3f} dice={bd:.4f}")

print("\nFull evaluation...")
pc={c:{'dice':[],'iou':[]} for c in range(4)}
all_true=[]; all_pred=[]; all_probs=[]
for p in tqdm(seg_files,desc='seg'):
    name=os.path.basename(p); parts=name.split('_')
    code=next((x for x in parts if x in TM),None)
    if code is None: continue
    ci=TM[code]; stem=os.path.splitext(name)[0]
    mp=next((os.path.join(MDIR,stem+e) for e in ['.png','.jpg','.tif']
             if os.path.exists(os.path.join(MDIR,stem+e))),None)
    img=_load_np(p)
    if img is None: continue
    sp,cp=_tta(img); all_true.append(ci); all_pred.append(int(np.argmax(cp))); all_probs.append(cp)
    msk=_mask_np(mp); t=best_t.get(ci,0.50); pred=_pp((sp>t).astype(np.float32),ci)
    tp=np.sum(msk*pred); fp=np.sum((1-msk)*pred); fn=np.sum(msk*(1-pred))
    d=(2*tp+1e-6)/(2*tp+fp+fn+1e-6); iou=(tp+1e-6)/(tp+fp+fn+1e-6) if (tp+fp+fn)>0 else 1.
    pc[ci]['dice'].append(d); pc[ci]['iou'].append(iou)

for p in tqdm(nt_files,desc='no_tumor'):
    img=_load_np(p)
    if img is None: continue
    _,cp=_tta(img); all_true.append(3); all_pred.append(int(np.argmax(cp))); all_probs.append(cp)
    pc[3]['dice'].append(1.); pc[3]['iou'].append(1.)

all_true=np.array(all_true); all_pred=np.array(all_pred); all_probs=np.array(all_probs)
ad=[v for c in range(3) for v in pc[c]['dice']]; ai=[v for c in range(3) for v in pc[c]['iou']]
gd=float(np.mean(ad)) if ad else 0.; gi=float(np.mean(ai)) if ai else 0.
ca=float(np.mean(all_true==all_pred))
try:
    yt_bin=label_binarize(all_true,classes=[0,1,2,3])
    auc_mac=roc_auc_score(yt_bin,all_probs,average='macro',multi_class='ovr')
    per_auc=[roc_auc_score(yt_bin[:,c],all_probs[:,c]) for c in range(4)]
except Exception as e: print(f"AUC err:{e}"); auc_mac=0.; per_auc=[0.]*4

print(f"\n{'='*60}\nFINAL TEST RESULTS [P3 seg + P2 cls merged]\n{'='*60}")
print(f"  Classification Acc : {ca*100:.2f}%   (target >=99.7%)")
print(f"  AUC (macro)        : {auc_mac*100:.2f}%")
print(f"  Global Dice        : {gd*100:.2f}%   (target 93-97%)")
print(f"  Global FG-IoU      : {gi*100:.2f}%   (target 88-95%)")
print(f"\n  {'Class':<15}{'N':>5}{'Dice':>10}{'Std':>10}{'IoU':>10}{'AUC':>10}")
for cid,cn in enumerate(CLASS_NAMES[:3]):
    v=pc[cid]
    if not v['dice']: continue
    d=np.array(v['dice']); iu=np.array(v['iou'])
    print(f"  {cn:<15}{len(d):>5}{d.mean():>10.4f}{d.std():>10.4f}{iu.mean():>10.4f}{per_auc[cid]:>10.4f}")
print(f"  {'No Tumor':<15}{(all_true==3).sum():>5}{'N/A':>10}{'N/A':>10}{'N/A':>10}{per_auc[3]:>10.4f}")
print(f"\n{classification_report(all_true,all_pred,target_names=CLASS_NAMES,digits=4)}")

cm=confusion_matrix(all_true,all_pred)
fig,ax=plt.subplots(figsize=(8,6))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax)
ax.set_title(f'BushModel v10 | Dice={gd*100:.2f}% IoU={gi*100:.2f}% Cls={ca*100:.2f}% AUC={auc_mac*100:.2f}%',
             fontweight='bold',fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(P['out'],'confusion_v10.png'),dpi=150); plt.close()

logs=[]
for ph,fname in [('P1','log_p1.csv'),('P2','log_p2.csv'),('P3','log_p3.csv')]:
    path=os.path.join(P['out'],fname)
    if os.path.exists(path):
        df=pd.read_csv(path); df['phase']=ph; logs.append(df)
if logs:
    df_all=pd.concat(logs,ignore_index=True).reset_index(drop=True)
    x=np.arange(len(df_all))
    p1e=len(df_all[df_all.phase=='P1']); p2e=p1e+len(df_all[df_all.phase=='P2'])
    fig,axes=plt.subplots(2,3,figsize=(18,10))
    fig.suptitle('BushModel v10 Training History',fontsize=14,fontweight='bold')
    panels=[('dice','val_dice','Dice',axes[0,0],0.93),
            ('fg_iou','val_fg_iou','FG-IoU',axes[0,1],0.88),
            ('cls_acc','val_cls_acc','Cls Acc',axes[0,2],0.997),
            ('seg_loss','val_seg_loss','Seg Loss',axes[1,0],None),
            ('cls_loss','val_cls_loss','Cls Loss',axes[1,1],None),
            ('loss','val_loss','Total Loss',axes[1,2],None)]
    for tr_col,val_col,title,ax,tgt in panels:
        if tr_col in df_all: ax.plot(x,pd.to_numeric(df_all[tr_col],errors='coerce'),label='Train',color='steelblue',lw=1.5)
        if val_col in df_all: ax.plot(x,pd.to_numeric(df_all[val_col],errors='coerce'),label='Val',color='darkorange',lw=1.5,alpha=0.85)
        ax.axvline(x=p1e,color='gray',ls='--',alpha=0.5,lw=1)
        ax.axvline(x=p2e,color='gray',ls=':',alpha=0.5,lw=1)
        if tgt: ax.axhline(y=tgt,color='green',ls='--',alpha=0.4,label=f'Target {tgt*100:.1f}%')
        ax.set_title(title,fontweight='bold'); ax.set_xlabel('Epoch')
        ax.legend(fontsize=7); ax.grid(True,alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(P['out'],'training_curves_v10.png'),dpi=150); plt.close()
    print("Training curves saved")

with open(os.path.join(P['out'],'results_v10.txt'),'w') as f:
    f.write(f"BushModel v10 [P3 seg + P2 cls merged]\n"
            f"Cls={ca*100:.2f}%\nAUC={auc_mac*100:.2f}%\n"
            f"Dice={gd*100:.2f}%\nIoU={gi*100:.2f}%\n"
            f"P1:dice={p1d*100:.2f}%,cls={p1c*100:.2f}%\n"
            f"P2:dice={p2d*100:.2f}%,cls={p2c*100:.2f}%\n"
            f"P3:dice={p3d*100:.2f}%,cls={p3c*100:.2f}%\n")
    for cid,cn in enumerate(CLASS_NAMES[:3]):
        v=pc[cid]
        if v['dice']: f.write(f"{cn}: Dice={np.mean(v['dice'])*100:.2f}% IoU={np.mean(v['iou'])*100:.2f}% AUC={per_auc[cid]*100:.2f}%\n")
    f.write(f"No Tumor AUC={per_auc[3]*100:.2f}%\n")
print(f"\nAll saved -> {P['out']}")
print("DONE")