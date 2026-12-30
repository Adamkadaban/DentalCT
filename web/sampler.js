// In-browser volume sampler — port of src/dentalct/sampler.py. vol: Int16Array, dims z,y,x.
// slice/plane return ImageData; panoramic/cross return raw gray strips that window() maps.
export function makeSampler(vol, z, y, x){
  const at=(k,j,i)=>vol[(k*y+j)*x+i];
  const clamp=(v,hi)=>v<0?0:v>hi?hi:v;
  function wl(v,wc,ww){ const lo=wc-ww/2; const t=(v-lo)/(ww||1); return t<0?0:t>1?255:t*255|0; }

  function slice(plane, idx, wc, ww){
    let w,h,get;
    if(plane==="axial"){ w=x;h=y;get=(c,r)=>at(idx,r,c); }
    else if(plane==="coronal"){ w=x;h=z;get=(c,r)=>at(z-1-r,idx,c); }
    else { w=y;h=z;get=(c,r)=>at(z-1-r,c,idx); }
    const img=new ImageData(w,h);
    for(let r=0,p=0;r<h;r++)for(let c=0;c<w;c++,p+=4){const g=wl(get(c,r),wc,ww);img.data[p]=img.data[p+1]=img.data[p+2]=g;img.data[p+3]=255;}
    return img;
  }
  const nslices={axial:z,coronal:y,sagittal:x};

  function window(raw,w,h,wc,ww){
    const img=new ImageData(w,h);
    for(let p=0,q=0;p<raw.length;p++,q+=4){const g=wl(raw[p],wc,ww);img.data[q]=img.data[q+1]=img.data[q+2]=g;img.data[q+3]=255;}
    return img;
  }
  // Column = arch position, row = superior→inferior; averages a ±thk voxel slab across the arch.
  function panoramicRaw(frame,thk=10){
    const N=frame.count,raw=new Float32Array(N*z);
    for(let i=0;i<N;i++){const [px,py]=frame.points[i],[nx,ny]=frame.normals[i],cols=[];
      for(let o=-thk;o<=thk;o++)cols.push(clamp(py+ny*o|0,y-1)*x+clamp(px+nx*o|0,x-1));
      for(let r=0;r<z;r++){const base=(z-1-r)*y*x;let s=0;for(const c of cols)s+=vol[base+c];raw[r*N+i]=s/cols.length;}}
    return raw;
  }
  // Column = offset across the arch (-half..half-1), bilinear in-plane, one voxel thick.
  function crossRaw(frame,index,half){
    const W=2*half,raw=new Float32Array(W*z),[px,py]=frame.points[index],[nx,ny]=frame.normals[index];
    for(let c=0;c<W;c++){const fx=clamp(px+nx*(c-half),x-1.001),fy=clamp(py+ny*(c-half),y-1.001),ix=fx|0,iy=fy|0,ax=fx-ix,ay=fy-iy;
      for(let r=0;r<z;r++){const base=(z-1-r)*y*x+iy*x+ix;
        raw[r*W+c]=(vol[base]*(1-ax)+vol[base+1]*ax)*(1-ay)+(vol[base+x]*(1-ax)+vol[base+x+1]*ax)*ay;}}
    return raw;
  }
  // size x size image of a flat section {base, du, dv} (see sections.mjs), trilinear.
  function plane({base,du,dv},size,wc,ww){
    const raw=new Float32Array(size*size).fill(-1000);
    for(let r=0,p=0;r<size;r++)for(let c=0;c<size;c++,p++){
      const fz=base[0]+c*du[0]+r*dv[0],fy=base[1]+c*du[1]+r*dv[1],fx=base[2]+c*du[2]+r*dv[2],i=Math.floor(fx),j=Math.floor(fy),k=Math.floor(fz);
      if(i<0||j<0||k<0||i>=x-1||j>=y-1||k>=z-1)continue;
      const q=(k*y+j)*x+i,s=y*x,ax=fx-i,ay=fy-j,az1=fz-k,mix=(o)=>(vol[o]*(1-ax)+vol[o+1]*ax)*(1-ay)+(vol[o+x]*(1-ax)+vol[o+x+1]*ax)*ay;
      raw[p]=mix(q)*(1-az1)+mix(q+s)*az1;
    }
    return window(raw,size,size,wc,ww);
  }
  return {slice,nslices,window,panoramicRaw,crossRaw,plane};
}
