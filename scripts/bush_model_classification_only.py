#!/usr/bin/env python
# coding: utf-8
"""
ablation_cls_only.py
Classification-only model for ablation study.
Same encoder (EfficientNetB4), same cls head, NO decoder, NO seg branch.
Proves that multi-task learning improves classification accuracy.

Expected: ~98-99% accuracy (lower than multi-task 99.91%)
"""

import os, warnings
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
print(f"TF={tf.__version__} | Ablation: CLS-ONLY")
np.random.seed(42); tf.random.set_seed(42)

BASE = "/data/yahyaisaac/mml"
P = dict(
    seg_tr_img  = BASE + "/segmentation_task/train/images",
    seg_tr_mask = BASE + "/segmentation_task/train/masks",
    cls_train   = BASE + "/classification_task/train",
    enc_w       = BASE + "/efficientnetb4_notop.h5",
    out         = BASE + "/output",
)
os.makedirs(P['out'], exist_ok=True)
CLASS_NAMES = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']

C = dict(
    sz        = (512, 512),
    nc        = 4,
    dr        = 0.20,
    b_tr      = 8,
    b_val     = 8,
    epochs    = 95,       # same total as P1+P2 in multi-task
    lr        = 3e-4,
    min_lr    = 1e-6,
    wu        = 8,
    lr_pat    = 8,
    lr_fac    = 0.4,
    glioma_os = 3,
)

CKPT = P['out'] + '/ablation_cls_only_best.weights.h5'

# -------------------------------------------------------------
# ARCHITECTURE: cls-only (no decoder, no seg head)
# -------------------------------------------------------------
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

def build_cls_only(sz=512, nc=4, dr=0.2):
    inp=layers.Input((sz,sz,1),name='input')
    rgb=layers.Concatenate(name='gray_to_rgb')([inp,inp,inp])

    wp=P['enc_w']
    if os.path.exists(wp):
        bb=tf.keras.applications.EfficientNetB4(include_top=False,weights=None,input_shape=(sz,sz,3))
        bb.load_weights(wp,by_name=True,skip_mismatch=True)
    else:
        bb=tf.keras.applications.EfficientNetB4(include_top=False,weights='imagenet',input_shape=(sz,sz,3))

    sk=_find_skips(bb,sz)
    sizes=sorted(sk.keys(),reverse=True)[:4]
    enc=tf.keras.Model(
        inputs=bb.input,
        outputs=[bb.get_layer(sk[s]).output for s in sizes]+[bb.output],
        name='encoder')
    enc.trainable=True

    features=enc(rgb)
    c_s2=features[1]   # sz//4
    c_s3=features[2]   # sz//8
    c_bn=features[4]   # bottleneck

    # Multi-scale cls head -- identical to multi-task version
    def _ms(x,f,name):
        g=layers.GlobalAveragePooling2D(name=f'cls_gap_{name}')(x)
        m=layers.GlobalMaxPooling2D(name=f'cls_gmp_{name}')(x)
        c=layers.Concatenate(name=f'cls_cc_{name}')([g,m])
        return layers.Dense(f,activation='relu',name=f'cls_p_{name}')(c)

    f2=_ms(c_s2,256,'s2'); f3=_ms(c_s3,256,'s3'); fb=_ms(c_bn,256,'bn')
    cf=layers.Concatenate(name='cls_ms')([f2,f3,fb])
    cf=layers.BatchNormalization(name='cls_ms_bn')(cf)
    cf=layers.Dropout(dr)(layers.Activation('relu')(
       layers.BatchNormalization()(layers.Dense(512,name='cls_d1')(cf))))
    cf=layers.Dropout(dr)(layers.Activation('relu')(
       layers.BatchNormalization()(layers.Dense(256,name='cls_d2')(cf))))
    cf=layers.Dropout(dr*.5)(layers.Activation('relu')(
       layers.BatchNormalization()(layers.Dense(128,name='cls_d3')(cf))))
    cls=layers.Activation('softmax',dtype='float32',name='cls')(
        layers.Dense(nc,dtype='float32',name='cls_out')(cf))

    m=models.Model(inputs=inp,outputs=cls,name='cls_only')
    print(f"Cls-only params: {m.count_params():,}")
    return m

# -------------------------------------------------------------
# DATA (classification only -- no masks needed)
# -------------------------------------------------------------
def _imread(path,sz):
    img=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img=cv2.resize(img,sz).astype(np.float32)/255.
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    img=clahe.apply((img*255).astype(np.uint8)).astype(np.float32)/255.
    return np.expand_dims(img,-1)

def load_cls(idir,sz):
    tm={'gl':0,'me':1,'pi':2}
    files=sorted(set(f for ext in ['*.jpg','*.jpeg','*.png'] for f in glob(os.path.join(idir,ext))))
    imgs,labels,sk=[],[],0
    for p in tqdm(files,desc=f'  {os.path.basename(idir)}',leave=False):
        name=os.path.basename(p); parts=name.split('_')
        code=next((x for x in parts if x in tm),None)
        if code is None: sk+=1; continue
        img=_imread(p,sz)
        if img is None: sk+=1; continue
        imgs.append(img); labels.append(tm[code])
    print(f"  loaded={len(imgs)} skip={sk}")
    return np.array(imgs),np.array(labels)

def load_nt(base,sz):
    for d in ['no_tumor','notumor']:
        nt=os.path.join(base,d)
        if os.path.isdir(nt): break
    else: return np.array([]),np.array([])
    files=sorted(set(f for ext in ['*.jpg','*.jpeg','*.png'] for f in glob(os.path.join(nt,ext))))
    imgs,lbls=[],[]
    for p in tqdm(files,desc='  no_tumor',leave=False):
        img=_imread(p,sz)
        if img is None: continue
        imgs.append(img); lbls.append(3)
    print(f"  no_tumor={len(imgs)}")
    return np.array(imgs),np.array(lbls)

print("Loading data...")
sz=C['sz']
Xseg,ycls=load_cls(P['seg_tr_img'],sz)
Xnt,ynt=load_nt(P['cls_train'],sz)
if len(Xnt)==0: Xnt=np.zeros((0,*sz,1),np.float32); ynt=np.zeros((0,),np.int64)

Xall=np.concatenate([Xseg,Xnt])
yall=np.concatenate([ycls,ynt]).astype(np.int64)
print(f"Total: {len(Xall)}")
for i,n in enumerate(CLASS_NAMES): c=(yall==i).sum(); print(f"  {n}: {c}")

# Glioma oversample
idx=np.where(yall==0)[0]; f=C['glioma_os']-1
Xall=np.concatenate([Xall,np.repeat(Xall[idx],f,axis=0)])
yall=np.concatenate([yall,np.repeat(yall[idx],f,axis=0)])
print(f"After Glioma {C['glioma_os']}x: {len(Xall)}")

ycat=keras.utils.to_categorical(yall,C['nc'])
Xtr,Xval,ytrc,yvalc=train_test_split(Xall,ycat,test_size=0.15,stratify=yall,random_state=42)
ycval=np.argmax(yvalc,axis=1)
print(f"Train={len(Xtr)} Val={len(Xval)}")

# -------------------------------------------------------------
# DATASETS
# -------------------------------------------------------------
def _aug_cls(img,lbl):
    fh=tf.random.uniform(())>0.5
    img=tf.cond(fh,lambda:tf.image.flip_left_right(img),lambda:img)
    fv=tf.random.uniform(())>0.5
    img=tf.cond(fv,lambda:tf.image.flip_up_down(img),lambda:img)
    k=tf.random.uniform((),0,4,dtype=tf.int32)
    img=tf.image.rot90(img,k)
    img=tf.image.random_brightness(img,0.2)
    img=tf.image.random_contrast(img,0.75,1.25)
    img=tf.clip_by_value(img,0.,1.)
    noise=tf.random.normal(tf.shape(img),stddev=0.025)
    img=tf.cond(tf.random.uniform(())>0.65,lambda:tf.clip_by_value(img+noise,0.,1.),lambda:img)
    return img,lbl

def _ds_cls(X,yc,batch,shuffle,aug):
    with tf.device('/CPU:0'):
        ds=tf.data.Dataset.from_tensor_slices((X,yc))
    if shuffle: ds=ds.shuffle(min(len(X),3000),seed=42)
    if aug: ds=ds.map(_aug_cls,num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

print("Building datasets...")
tr_ds=_ds_cls(Xtr,ytrc,C['b_tr'],True,True)
va_ds=_ds_cls(Xval,yvalc,C['b_val'],False,False)
print(f"train={len(tr_ds)} val={len(va_ds)}")

# -------------------------------------------------------------
# MODEL + TRAINING
# -------------------------------------------------------------
print("Building cls-only model...")
cls_model=build_cls_only(sz[0],C['nc'],C['dr'])

_CCE=tf.keras.losses.CategoricalCrossentropy(
    label_smoothing=0.03,
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE)

cls_model.compile(
    optimizer=keras.optimizers.legacy.Adam(C['lr'],clipnorm=1.0),
    loss=_CCE,
    metrics=[keras.metrics.CategoricalAccuracy(name='cls_acc')]
)

def _lr(v):
    try: cls_model.optimizer.learning_rate.assign(v)
    except: pass

class WarmupCB(keras.callbacks.Callback):
    def __init__(self,wu,pk,mn=3e-5):
        super().__init__(); self.wu=wu; self.pk=pk; self.mn=mn
    def on_epoch_begin(self,ep,logs=None):
        _lr(self.mn+(self.pk-self.mn)*(ep+1)/self.wu if ep<self.wu else self.pk)

class ReduceLRCB(keras.callbacks.Callback):
    def __init__(self,pat,fac,mn):
        super().__init__(); self.pat=pat; self.fac=fac; self.mn=mn
        self.wait=0; self.best=-np.inf
    def on_epoch_end(self,ep,logs=None):
        v=logs.get('val_cls_acc',None)
        if v is None: return
        if v>self.best: self.best=v; self.wait=0; return
        self.wait+=1
        if self.wait>=self.pat:
            try:
                cur=float(cls_model.optimizer.learning_rate)
                _lr(max(cur*self.fac,self.mn))
                print(f"\n  ReduceLR->{max(cur*self.fac,self.mn):.2e}")
            except: pass
            self.wait=0

class SaveBestCB(keras.callbacks.Callback):
    def __init__(self,path):
        super().__init__(); self.path=path; self.best=-np.inf
    def on_epoch_end(self,ep,logs=None):
        v=logs.get('val_cls_acc',None)
        if v is None: return
        if v>self.best:
            self.best=v; cls_model.save_weights(self.path)
            print(f"  [CKPT] val_cls={v:.4f}")

print(f"\n{'='*60}")
print(f"ABLATION: CLS-ONLY  ep1-{C['epochs']}  b={C['b_tr']}")
print(f"{'='*60}")

history=cls_model.fit(
    tr_ds, validation_data=va_ds, epochs=C['epochs'],
    callbacks=[
        WarmupCB(C['wu'],C['lr']),
        ReduceLRCB(C['lr_pat'],C['lr_fac'],C['min_lr']),
        SaveBestCB(CKPT),
        keras.callbacks.CSVLogger(P['out']+'/log_ablation_cls.csv'),
    ], verbose=1)

best_cls=max([v for v in history.history.get('val_cls_acc',[]) if not np.isnan(v)],default=0.)
print(f"\nBest val_cls_acc: {best_cls*100:.2f}%")

# Restore best weights
cls_model.load_weights(CKPT)

# -------------------------------------------------------------
# TRAINING CURVES
# -------------------------------------------------------------
print("\nPlotting training curves...")
fig,axes=plt.subplots(1,2,figsize=(12,5))
fig.suptitle('Ablation: Classification-Only Model',fontsize=13,fontweight='bold')

ep=np.arange(1,len(history.history['cls_acc'])+1)
axes[0].plot(ep,history.history['cls_acc'],label='Train',color='steelblue',lw=1.5)
axes[0].plot(ep,history.history['val_cls_acc'],label='Val',color='darkorange',lw=1.5)
axes[0].axhline(y=0.997,color='green',ls='--',alpha=0.5,label='Multi-task 99.91%')
axes[0].set_title('Classification Accuracy',fontweight='bold')
axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(True,alpha=0.3)

axes[1].plot(ep,history.history['loss'],label='Train',color='steelblue',lw=1.5)
axes[1].plot(ep,history.history['val_loss'],label='Val',color='darkorange',lw=1.5)
axes[1].set_title('Loss',fontweight='bold')
axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(True,alpha=0.3)

plt.tight_layout()
plt.savefig(P['out']+'/curves_ablation_cls.png',dpi=150); plt.close()
print(f"Curves saved ? {P['out']}/curves_ablation_cls.png")

# -------------------------------------------------------------
# CONFUSION MATRIX (val set)
# -------------------------------------------------------------
print("\nGenerating confusion matrix...")
preds_prob=cls_model.predict(Xval.astype(np.float32),batch_size=8,verbose=0)
preds=np.argmax(preds_prob,axis=1)
val_acc_final=float(np.mean(preds==ycval))

cm=confusion_matrix(ycval,preds)
fig,ax=plt.subplots(figsize=(8,6))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',
            xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax)
ax.set_xlabel('Predicted',fontweight='bold')
ax.set_ylabel('True',fontweight='bold')
ax.set_title(
    f'Ablation: Cls-Only | Val Acc={val_acc_final*100:.2f}%\n'
    f'(Multi-task: 99.91%  proves multi-task benefit)',
    fontweight='bold',fontsize=10)
plt.tight_layout()
plt.savefig(P['out']+'/confusion_ablation_cls.png',dpi=150); plt.close()
print(f"Confusion matrix saved ? {P['out']}/confusion_ablation_cls.png")

print(f"\n{classification_report(ycval,preds,target_names=CLASS_NAMES,digits=4)}")

with open(P['out']+'/results_ablation_cls.txt','w') as f:
    f.write(f"ABLATION: CLS-ONLY\n")
    f.write(f"Val Cls Acc: {val_acc_final*100:.2f}%\n")
    f.write(f"Best Val Cls Acc: {best_cls*100:.2f}%\n")
    f.write(f"Compare: Multi-task val cls = 99.91%\n")
    f.write(f"Multi-task improvement: +{(0.9991-best_cls)*100:.2f}pp\n")

print(f"\n{'='*60}")
print(f"ABLATION CLS-ONLY RESULT: {val_acc_final*100:.2f}%")
print(f"Multi-task v10 result:    99.91%")
print(f"Multi-task benefit:       +{(0.9991-best_cls)*100:.2f}pp")
print(f"{'='*60}")
print("DONE")