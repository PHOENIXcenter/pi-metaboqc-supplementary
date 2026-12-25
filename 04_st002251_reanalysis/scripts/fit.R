options(digits=16)
suppressPackageStartupMessages(library(pls))
suppressPackageStartupMessages(library(MetaboAnalystR))
options(warn=2)
setwd("work")
cvlog <- list()
set.seed(2251)
for (mode in c("Pos","Neg")) {
  meta <- read.csv(paste0(mode,"_meta.csv"))
  ft <- read.csv(paste0(mode,"_features.csv"), stringsAsFactors=FALSE, encoding="UTF-8")
  ep <- meta$ep==1
  cohort <- factor(meta$cohort[!ep],levels=1:4)
  set.seed(2251)
  folds <- lapply(1:10,function(i)integer())
  for (lev in levels(cohort)) {
    ids <- sample(which(cohort==lev))
    idx <- rep(sample(1:10),length.out=length(ids))
    for (j in 1:10) folds[[j]] <- c(folds[[j]],ids[idx==j])
  }
  stopifnot(all(sort(unlist(folds))==seq_len(sum(!ep))))
  for (stage in c("raw","final")) {
    d <- as.matrix(read.csv(paste0(mode,"_",stage,".csv"),header=FALSE,row.names=1))
    f <- ft[match(rownames(d),ft$key),]
    stopifnot(all(f$key==rownames(d)),ncol(d)==length(ep))
    ans <- data.frame(key=f$key)
    for (group in c("main","ics")) {
      pick <- if(group=="main") rep(TRUE,length(ep)) else meta$ics==1
      a <- d[,pick & ep,drop=FALSE]
      b <- d[,pick & !ep,drop=FALSE]
      res <- vapply(seq_len(nrow(d)),function(i){
        z<-wilcox.test(a[i,],b[i,],alternative="two.sided",exact=FALSE,correct=TRUE)
        u<-unname(z$statistic)/(ncol(a)*ncol(b))
        c(p=z$p.value,auc=max(u,1-u))
      },numeric(2))
      ans[[paste0(group,"_log2FC")]]<-log2(rowMeans(a)/rowMeans(b))
      ans[[paste0(group,"_p")]]<-p<-res[1,]
      ans[[paste0(group,"_auc")]]<-res[2,]
      for (family in c("input","all","named","named_input")) {
        use<-switch(family,input=rep(TRUE,nrow(f)),all=f$QC=="retained",named=f$QC=="retained" & f$named==1,named_input=f$named==1)
        q<-rep(NA_real_,length(p))
        q[use]<-p.adjust(p[use],method="BH")
        ans[[paste0(group,"_q_",family)]]<-q
      }
    }
    for (model in c("named","reference","all_named","named_input","fixed_hits","named_log")) {
      sig<-function(q) !is.na(q)&q<.10&ans$main_p<.05
      use<-switch(model,reference=f$published==1, named=sig(ans$main_q_named), all_named=f$named==1 & sig(ans$main_q_all), named_input=sig(ans$main_q_named_input),fixed_hits=f$published==1 & sig(ans$main_q_named),named_log=sig(ans$main_q_named))
      mat<-t(d[use,!ep,drop=FALSE])
      if (model=="named_log") mat<-log2(mat)
      datmat<-scale(mat)
      for (enc in c("numeric","categorical")) {
        cls <- if(enc=="numeric") scale(as.numeric(cohort)) else model.matrix(~cohort-1)
        reg<-plsr(cls~datmat,method="oscorespls",ncomp=3,validation="CV",segments=folds,maxit=5000)
        # Cumulative VIP weighted by total explained response SS across all columns.
        W <- reg$loading.weights
        ss <- colSums(reg$Yloadings^2)*colSums(reg$scores^2)
        v <- sweep(W^2,2,ss/colSums(W^2),"*")
        vip <- sqrt(nrow(W)*sweep(t(apply(v,1,cumsum)),2,cumsum(ss),"/"))
        if(enc=="numeric"){
          ref<-MetaboAnalystR:::.calculate.pls.vip(reg,3)
          stopifnot(max(abs(ref[rownames(vip),]-vip))<1e-8)
        }
        prefix<-if(enc=="numeric") model else paste0(model,"_cat")
        for (j in 1:3) ans[[paste0(prefix,"_vip",j)]]<-vip[match(f$key,rownames(vip)),j]
        flagged<-apply(vip,1,max)>=1
        cv<-pls::R2(reg,estimate="CV")$val[1,,2:4,drop=FALSE]
        cvlog[[length(cvlog)+1]]<-data.frame(mode=mode,stage=stage,model=model,encoding=enc,n=ncol(datmat),flagged=sum(flagged),component=1:3,Xvar_pct=unname(explvar(reg)),Q2_average=apply(cv,3,mean))
      }
    }
    write.csv(ans,paste0(mode,"_",stage,"_stats.csv"),row.names=FALSE,na="")
  }
}
write.csv(do.call(rbind,cvlog),"../model_cv.csv",row.names=FALSE)
capture.output(sessionInfo(),file="../R_session.txt")


