// WebGL2 ray caster for the 3D pane. Everything drawn is a smooth surface in the scan: tissue is a
// density surface, teeth, pulp and canals are surfaces of the anatomy fields (see anatomy.mjs).
// World units are millimetres, centred on the volume; axes x (patient left), y (posterior), z (up).
// While the view is still, frames with sub-pixel jitter accumulate into a clean, antialiased image.
import { dilate } from "./anatomy.mjs?v=20261230h";

const LOW = -1000, SPAN = 4071;

const VERTEX = `#version 300 es
in vec2 p;void main(){gl_Position=vec4(p,0,1);}`;
const SHOW = `#version 300 es
precision highp float;uniform sampler2D image;uniform vec2 size;out vec4 o;
void main(){vec4 c=texture(image,gl_FragCoord.xy/size);o=vec4(c.rgb/max(c.a,1.),1);}`;
const TRACE = `#version 300 es
precision highp float;precision highp int;precision highp sampler3D;
uniform sampler3D vol,seg,sel,pulp,shade;
uniform vec3 half_,voxel,target,segScale,segN,pulpN,selColor;
uniform mat3 R;uniform vec2 size,jitter;uniform vec4 fov;
uniform float dist,panx,pany,thr,seed,quality;
uniform float ctx,shell,showPulp,showCanal,canalSide,tint;
uniform int mode,hasSeg,selected,allTeeth,hovering,hideUpper,hideLower,hasPulp;
out vec4 o;
const vec3 BG=vec3(.031,.043,.055);

// World (mm) -> texture coordinates of each grid.
vec3 volAt(vec3 p){return p/half_*.5+.5;}
vec3 segAt(vec3 p){vec3 full=(p/half_*.5+.5)*(2.*half_/voxel)-.5;return (full*segScale+.5)/segN;}
float density(vec3 p){return texture(vol,volAt(p)).r;}
// Tricubic B-spline density (8 linear taps): removes the voxel facets that make bone look rough.
float softDensity(vec3 p){
  vec3 n=vec3(textureSize(vol,0)),c=volAt(p)*n-.5,i=floor(c),f=c-i,g=1.-f;
  vec3 w0=g*g*g/6.,w1=2./3.-.5*f*f*(2.-f),w2=2./3.-.5*g*g*(2.-g),w3=f*f*f/6.,a=w0+w1,b=w2+w3;
  vec3 l=(i-.5+w1/a)/n,h=(i+1.5+w3/b)/n;
  return mix(mix(mix(texture(vol,vec3(h.x,h.y,h.z)).r,texture(vol,vec3(l.x,h.y,h.z)).r,a.x),mix(texture(vol,vec3(h.x,l.y,h.z)).r,texture(vol,vec3(l.x,l.y,h.z)).r,a.x),a.y),
    mix(mix(texture(vol,vec3(h.x,h.y,l.z)).r,texture(vol,vec3(l.x,h.y,l.z)).r,a.x),mix(texture(vol,vec3(h.x,l.y,l.z)).r,texture(vol,vec3(l.x,l.y,l.z)).r,a.x),a.y),a.z);
}
float fovFade(vec3 p){return fov.z>0.?fov.z-length(p.xy-fov.xy):1e3;}
bool isolating(){return selected==1||allTeeth==1;}
// Signed values, positive inside. All are scaled so 1 is roughly one millimetre of depth.
float solidOf(float d){return (d-thr)*9.;}
float jawCut(vec4 s){float up=(s.a-.5)*2.,cut=1e3;if(hideUpper==1)cut=min(cut,-up);if(hideLower==1)cut=min(cut,up);return cut;}
float both(float a,float b){float k=.12,h=clamp(.5+.5*(b-a)/k,0.,1.);return mix(b,a,h)-k*h*(1.-h);}
// Kept structure: the selected tooth and/or all teeth. Rest: everything else.
float keptOf(vec4 s,vec2 pick){float a=allTeeth==1?min((s.r-.5)*1.6,jawCut(s)):-1.;return selected==1?max(a,(pick.r-.5)*1.6):a;}
struct Fields{float solid,kept,rest,canal,pulp;};
Fields fieldsAt(vec3 p,float d){
  Fields f;vec4 s=hasSeg==1?texture(seg,segAt(p)):vec4(0);vec2 pick=hasSeg==1?texture(sel,segAt(p)).rg:vec2(0);
  vec3 around=texture(shade,volAt(p)).rgb;
  // Scatter as bright as bone floats in soft tissue: keep only what lies where jaws and teeth are
  // or, before teeth are found, what sits in a dense neighbourhood.
  float edge=fovFade(p),real=hasSeg==1?max((s.b-.5)*2.,hideUpper+hideLower>0?-1.:(around.g-.2)*7.):(around.g-.09)*9.,cut=hasSeg==1?jawCut(s):1e3;
  float doubt=hasSeg==1?1.-smoothstep(.55,.95,s.b):0.; // just outside labelled bone and teeth, ask for more density
  f.kept=-1.;f.solid=min(min(solidOf(d)-doubt*1.3,edge*.6),min(real,cut));
  f.rest=min(min((around.r-.4)*2.2,edge*.6),min(real,cut)); // context: smoothed outline only
  if(isolating()){float k=keptOf(s,pick);f.kept=min(both(k,solidOf(d)+1.1),edge*.6);f.rest=min(f.rest,-k-.1);}
  f.canal=showCanal>0.&&isolating()&&p.x*canalSide>=0.?min((s.g-.5)*1.4,cut):-1.;
  f.pulp=-1.;if(hasPulp==1&&showPulp>0.&&isolating()){float q=texture(pulp,volAt(p)).r;f.pulp=min((q-.5)*.8,keptOf(s,pick)+.35);}
  return f;}
vec3 gradient(vec3 p,int kind,float e){
  vec3 g=vec3(0);
  for(int i=0;i<4;i++){vec3 k=i==0?vec3(1,-1,-1):i==1?vec3(-1,-1,1):i==2?vec3(-1,1,-1):vec3(1,1,1);vec3 q=p+k*e;
    float d=softDensity(q);Fields f=fieldsAt(q,d);g+=k*(kind==0?f.solid:kind==1?f.kept:kind==2?f.canal:kind==3?f.pulp:f.rest);}
  float l=length(g);return l>1e-6?-g/l:vec3(0,0,1);}
float hash(vec2 s){return fract(52.9829189*fract(dot(s,vec2(.06711056,.00583715))));}
bool box(vec3 ro,vec3 rd,out float t0,out float t1){vec3 a=(-half_-ro)/rd,b=(half_-ro)/rd,mn=min(a,b),mx=max(a,b);t0=max(max(mn.x,mn.y),max(mn.z,0.));t1=min(min(mx.x,mx.y),mx.z);return t1>t0;}

// Soft shadow and ambient light come from a low-resolution occupancy volume:
// shade.r blurred over ~1 mm, .g over ~3 mm, .b the largest density in each cell (for skipping).
float shadow(vec3 p,vec3 l){float s=0.;for(int i=0;i<9;i++){float t=1.6+float(i)*(1.5+.35*float(i));s+=texture(shade,volAt(p+l*t)).r*(1.-float(i)/11.);}return exp(-s*.75);}
vec3 light(vec3 p,vec3 n,vec3 v,vec3 base,float gloss,float wrap,float scene){
  base=pow(base,vec3(2.2));
  vec3 key=normalize(R*vec3(-.45,.62,.72)),fill=normalize(R*vec3(.75,.05,.5)),up=normalize(R*vec3(0,1,.15));
  float occ=clamp(1.25-1.1*texture(shade,volAt(p+n*1.2)).g-.35*texture(shade,volAt(p+n*.7)).r,.12,1.);occ=mix(1.,occ,scene);
  float sh=mix(1.,shadow(p+n*.5,key),scene*.85);
  float k=max((dot(n,key)+wrap)/(1.+wrap),0.),f=max((dot(n,fill)+.3)/1.3,0.),s=dot(n,up)*.5+.5;
  vec3 amb=mix(vec3(.10,.09,.085),vec3(.40,.44,.50),s)*occ;
  // Cavities pick up a warm bounce instead of going grey.
  vec3 bounce=base*(1.-occ)*vec3(.16,.075,.045);
  vec3 h=normalize(key+v);float nh=max(dot(n,h),0.),nv=max(dot(n,v),0.),fres=.04+.96*pow(1.-max(dot(v,h),0.),5.);
  float spec=(pow(nh,mix(18.,90.,gloss))*mix(.25,1.5,gloss)*sh+pow(1.-nv,4.)*.22*occ*gloss)*(fres*6.);
  return base*(k*sh*vec3(1.20,1.13,1.02)+f*vec3(.20,.24,.30)*occ+amb)+bounce+spec*vec3(1.,.98,.95);}
vec3 boneColor(float d){return mix(vec3(.62,.525,.42),vec3(.80,.74,.635),smoothstep(thr,thr+.22,d));}
vec3 toothColor(float d){return mix(vec3(.76,.67,.525),vec3(.91,.895,.85),smoothstep(.50,.80,d));}
vec4 shadeAt(vec3 p,vec3 rd,int kind){
  vec3 n=gradient(p,kind,kind==1?.17:.2),v=-rd;if(dot(n,v)<0.)n=normalize(n+v*(-dot(n,v)+.02));
  if(kind==2)return vec4(light(p,n,v,vec3(.32,.74,.42),.35,.35,0.),1);
  if(kind==3)return vec4(light(p,n,v,vec3(.88,.32,.38),.45,.35,0.),1);
  if(kind<2&&fovFade(p)<.12){float g=mix(.34,1.,smoothstep(.3,.85,density(p)));return vec4(pow(vec3(g)*vec3(.80,.83,.86),vec3(2.2))*(.55+.25*max(dot(n,v),0.)),1);}
  vec4 s=hasSeg==1?texture(seg,segAt(p-n*.25)):vec4(0);vec2 pick=hasSeg==1?texture(sel,segAt(p-n*.25)).rg:vec2(0);
  float inner=max(softDensity(p-n*.35),softDensity(p-n*.7)),tooth=kind==1?1.:smoothstep(.3,.6,s.r);
  vec3 base=mix(boneColor(inner),toothColor(inner),tooth);
  base=mix(base,base*.35+selColor*.6,tint*smoothstep(.3,.6,pick.r));
  if(hovering==1)base=mix(base,vec3(.42,.80,.92),.42*smoothstep(.3,.6,pick.g));
  return vec4(light(p,n,v,base,mix(.12,.8,tooth*smoothstep(.45,.75,inner)),mix(.18,.42,tooth),kind==0?1.:allTeeth==1?.45:.15),1);}

vec3 tone(vec3 c){c*=.95;c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);return pow(clamp(c,0.,1.),vec3(1./2.2));}
void main(){
  vec2 uv=((gl_FragCoord.xy+jitter)/size)*2.-1.;float aspect=size.x/size.y;
  vec3 rd=R*normalize(vec3(uv.x*aspect,uv.y,-2.6)),ro=target+R*vec3(panx,pany,dist);
  vec3 back=mix(BG*1.25,BG*.6,length(uv)*.6);
  float t0,t1;if(!box(ro,rd,t0,t1)){o=vec4(back,1);return;}
  float unit=min(voxel.x,voxel.z),st=unit*mix(2.2,.9,quality),t=t0+st*fract(hash(gl_FragCoord.xy)+seed*.61803);
  vec3 cell=2.*half_/vec3(textureSize(shade,0));
  bool iso=isolating();vec3 acc=vec3(0);float through=1.;

  if(mode==1){ // maximum intensity projection; context dims while isolating
    float best=0.,mark=0.,pm=0.,cm=0.;
    for(int i=0;i<3000&&t<t1;i++){vec3 p=ro+rd*t;float d=density(p);vec4 s=hasSeg==1?texture(seg,segAt(p)):vec4(0);vec2 pick=hasSeg==1?texture(sel,segAt(p)).rg:vec2(0);
      float keep=iso?smoothstep(.3,.6,max(selected==1?pick.r:0.,allTeeth==1?s.r:0.)):1.,m=d*mix(max(ctx,.1),1.,keep)*smoothstep(0.,3.,fovFade(p));
      if(hasSeg==1&&jawCut(s)<0.&&!(selected==1&&pick.r>.5))m=0.;
      if(m>best){best=m;mark=iso&&selected==1?smoothstep(.3,.6,pick.r):0.;}
      if(iso&&hasPulp==1)pm=max(pm,showPulp*texture(pulp,volAt(p)).r*step(.3,keep));if(iso&&p.x*canalSide>=0.)cm=max(cm,showCanal*s.g);t+=st;}
    float g=pow(clamp((best-.18)*1.35,0.,1.),1.15);vec3 c=mix(vec3(g),selColor*g*1.3,mark*.35);
    c=mix(c,vec3(.94,.46,.56),smoothstep(.4,.6,pm)*.55);c=mix(c,vec3(.46,.86,.5),smoothstep(.4,.6,cm)*.5);o=vec4(c,1);return;}

  Fields before=Fields(-1.,-1.,-1.,-1.,-1.);float prev=t,glass=0.;
  for(int i=0;i<4000;i++){
    if(t>t1||through<.02)break;
    vec3 p=ro+rd*t;
    // Skip cells that can't contain any surface.
    vec3 sc=texelFetch(shade,clamp(ivec3(volAt(p)*vec3(textureSize(shade,0))),ivec3(0),textureSize(shade,0)-1),0).rgb;
    if(sc.b<thr-.12&&!iso){vec3 lo=floor(volAt(p)*vec3(textureSize(shade,0)))*cell-half_,e=(mix(lo,lo+cell,step(0.,rd))-p)/rd;prev=t;t+=max(min(min(e.x,e.y),e.z),0.)+st*.5;before=Fields(-1.,-1.,-1.,-1.,-1.);continue;}
    float d=density(p);Fields f=fieldsAt(p,d);
    int kind=-1;float a=0.,b=1.;
    if(!iso){if(f.solid>0.&&before.solid<=0.){kind=0;a=before.solid;b=f.solid;}}
    else{
      if(f.pulp>0.&&before.pulp<=0.){kind=3;a=before.pulp;b=f.pulp;}
      else if(f.canal>0.&&before.canal<=0.){kind=2;a=before.canal;b=f.canal;}
      else if(f.kept>0.&&before.kept<=0.){kind=1;a=before.kept;b=f.kept;}
      if((f.rest>0.)!=(before.rest>0.)&&ctx>0.){ // surroundings: clear shells that only show at grazing angles
        float q=mix(prev,t,clamp(before.rest/(before.rest-f.rest),0.,1.));vec3 n=gradient(ro+rd*q,4,.7);float edge=1.-abs(dot(n,rd));
        float al=ctx*(.10+.75*edge*edge)*(1.-smoothstep(.0,3.5,glass));glass+=al;acc+=through*al*vec3(.60,.66,.70);through*=1.-al;}}
    if(kind>=0){
      float lo=prev,hi=t,q=mix(lo,hi,clamp(a/(a-b),0.,1.));
      for(int j=0;j<4;j++){vec3 r=ro+rd*q;Fields g=fieldsAt(r,softDensity(r));float s=kind==0?g.solid:kind==1?g.kept:kind==2?g.canal:g.pulp;if(s>0.)hi=q;else lo=q;q=.5*(lo+hi);}
      vec4 c=shadeAt(ro+rd*q,rd,kind);float al=1.;
      if(kind==1&&shell<.99){vec3 n=gradient(ro+rd*q,1,.2);float e=1.-abs(dot(n,rd));al=mix(shell*.55,1.,e*e*e*.8);al=mix(al,1.,smoothstep(.6,1.,shell));}
      acc+=through*al*tone(c.rgb);through*=1.-al;}
    before=f;prev=t;t+=st;}
  o=vec4(acc+through*back,1);}`;

const VIEWS = {
  front: [1, 0, 0, 0, 0, 1, 0, -1, 0], back: [-1, 0, 0, 0, 0, 1, 0, 1, 0], left: [0, 1, 0, 0, 0, 1, 1, 0, 0],
  right: [0, -1, 0, 0, 0, 1, -1, 0, 0], top: [1, 0, 0, 0, 1, 0, 0, 0, 1], bottom: [1, 0, 0, 0, -1, 0, 0, 0, -1],
};
const SAMPLES = 24; // accumulated frames for a still image

// source: {volume: Int16Array, shape [z,y,x], spacing [z,y,x] mm, detail: "full" | "half", fov, cancelled()}
// callbacks: onPick(id | -1), label(id)
export async function initVolume(canvas, source, callbacks = {}) {
  const gl = canvas.getContext("webgl2", { antialias: false, powerPreference: "high-performance" });
  if (!gl) return null;
  if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) return null;
  gl.getExtension("OES_texture_float_linear");
  const events = new AbortController(), signal = events.signal;
  const { shape, spacing } = source, [z, y, x] = shape;
  let active = true, disposed = false, scheduled = false, idleTimer = 0, interacting = false, samples = 0, scale = 1, lastFrame = 0;

  const programs = [];
  const compile = (type, text) => {
    const shader = gl.createShader(type); gl.shaderSource(shader, text); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  };
  const link = (fragment) => {
    const program = gl.createProgram(), parts = [compile(gl.VERTEX_SHADER, VERTEX), compile(gl.FRAGMENT_SHADER, fragment)];
    parts.forEach((s) => gl.attachShader(program, s)); gl.bindAttribLocation(program, 0, "p"); gl.linkProgram(program); parts.forEach((s) => gl.deleteShader(s));
    if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(program));
    const cache = new Map(); programs.push(program);
    return { program, at: (name) => { if (!cache.has(name)) cache.set(name, gl.getUniformLocation(program, name)); return cache.get(name); } };
  };
  const trace = link(TRACE), show = link(SHOW);
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const triangle = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, triangle);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  const textures = [];
  function texture(unit, internal, format, type, size, data) {
    const handle = gl.createTexture(); textures.push(handle);
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_3D, handle);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
    const replace = (nextSize, nextData) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_3D, handle); gl.texImage3D(gl.TEXTURE_3D, 0, internal, ...nextSize, 0, format, type, nextData); };
    replace(size, data);
    return { handle, replace };
  }

  // Density texture: half floats, so normals aren't quantised. "half" averages 2x2x2 voxels.
  const step = source.detail === "full" ? 1 : 2, coarse = [Math.ceil(x / step), Math.ceil(y / step), Math.ceil(z / step)];
  const pixelHalf = halfFloatTable();
  const volume = texture(0, gl.R16F, gl.RED, gl.HALF_FLOAT, coarse, null);
  const density = new Uint8Array(Math.ceil(x / 2) * Math.ceil(y / 2) * Math.ceil(z / 2)), pick2 = [Math.ceil(x / 2), Math.ceil(y / 2), Math.ceil(z / 2)];
  {
    const slab = new Uint16Array(coarse[0] * coarse[1]), v = source.volume;
    let last = performance.now();
    for (let k = 0; k < coarse[2]; k++) {
      for (let j = 0, p = 0; j < coarse[1]; j++) for (let i = 0; i < coarse[0]; i++, p++) {
        if (step === 1) slab[p] = pixelHalf[v[(k * y + j) * x + i] + 32768];
        else {
          const k0 = 2 * k, k1 = Math.min(k0 + 1, z - 1), j0 = 2 * j, j1 = Math.min(j0 + 1, y - 1), i0 = 2 * i, i1 = Math.min(i0 + 1, x - 1);
          const a = (k0 * y + j0) * x, b = (k0 * y + j1) * x, c = (k1 * y + j0) * x, d = (k1 * y + j1) * x;
          slab[p] = pixelHalf[Math.round((v[a + i0] + v[a + i1] + v[b + i0] + v[b + i1] + v[c + i0] + v[c + i1] + v[d + i0] + v[d + i1]) / 8) + 32768];
        }
      }
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, volume.handle);
      gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, k, coarse[0], coarse[1], 1, gl.RED, gl.HALF_FLOAT, slab);
      if (performance.now() - last > 30) { await new Promise((r) => setTimeout(r, 0)); last = performance.now(); if (gl.isContextLost() || source.cancelled?.()) { textures.forEach((t) => gl.deleteTexture(t)); return null; } }
    }
    for (let k = 0, p = 0; k < pick2[2]; k++) for (let j = 0; j < pick2[1]; j++) for (let i = 0; i < pick2[0]; i++, p++) {
      const t = (v[(2 * k * y + 2 * j) * x + 2 * i] - LOW) / SPAN * 255; density[p] = t < 0 ? 0 : t > 255 ? 255 : t;
    }
  }
  const shade = texture(4, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, [1, 1, 1], new Uint8Array(4));
  const segmentation = texture(1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, [1, 1, 1], new Uint8Array(4));
  const selection = texture(2, gl.RG8, gl.RG, gl.UNSIGNED_BYTE, [1, 1, 1], new Uint8Array(2));
  const pulpTexture = texture(3, gl.R8, gl.RED, gl.UNSIGNED_BYTE, [1, 1, 1], new Uint8Array(1));

  const half = [x * spacing[2] / 2, y * spacing[1] / 2, z * spacing[0] / 2], radius = Math.hypot(...half);
  const state = { M: VIEWS.front.slice(), target: [0, 0, 0], dist: 0, panx: 0, pany: 0, thr: 0.35, mode: 0,
    ctx: 0.25, shell: 1, pulp: 0, canal: 0, canalSide: 0, allTeeth: 0, sel: 0, marked: 0, hov: 0, hideUpper: 0, hideLower: 0, color: [0.5, 0.8, 0.8] };
  let anatomy = null, shadeThreshold = -1, animation = null;

  // Occupancy at ~8 voxels per cell, blurred at two radii, plus the largest density per cell.
  function buildShade() {
    if (shadeThreshold === state.thr) return;
    shadeThreshold = state.thr;
    const cell = 4, [dx, dy, dz] = pick2, size = [Math.ceil(dx / cell), Math.ceil(dy / cell), Math.ceil(dz / cell)], n = size[0] * size[1] * size[2];
    const full = new Float32Array(n), top = new Uint8Array(n), count = new Uint8Array(n), limit = state.thr * 255;
    for (let k = 0, p = 0; k < dz; k++) for (let j = 0; j < dy; j++) { const row = (Math.floor(k / cell) * size[1] + Math.floor(j / cell)) * size[0]; for (let i = 0; i < dx; i++, p++) { const c = row + (i >> 2), d = density[p]; if (d > top[c]) top[c] = d; if (d > limit) full[c]++; count[c]++; } }
    for (let c = 0; c < n; c++) full[c] /= count[c] || 1;
    const near = blur(full, size, 1), far = blur(blur(full, size, 2), size, 3), grown = dilate(top, [size[2], size[1], size[0]]), out = new Uint8Array(n * 4);
    for (let c = 0; c < n; c++) { out[c * 4] = near[c] * 255; out[c * 4 + 1] = far[c] * 255; out[c * 4 + 2] = grown[c]; }
    shade.replace(size, out);
  }

  // ---------- camera ----------
  const rotate = (v) => [0, 1, 2].map((i) => state.M[i] * v[0] + state.M[3 + i] * v[1] + state.M[6 + i] * v[2]);
  function multiply(a, b) {
    const c = new Array(9).fill(0);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) c[i * 3 + j] = a[j] * b[i * 3] + a[3 + j] * b[i * 3 + 1] + a[6 + j] * b[i * 3 + 2];
    return c;
  }
  function spin(dx, dy) {
    const cx = Math.cos(dy), sx = Math.sin(dy), cy = Math.cos(dx), sy = Math.sin(dx);
    state.M = multiply(state.M, [cy, 0, -sy, 0, 1, 0, sy, 0, cy]); state.M = multiply(state.M, [1, 0, 0, 0, cx, sx, 0, -sx, cx]);
  }
  const fitDistance = (r) => { const aspect = (canvas.clientWidth || 1) / (canvas.clientHeight || 1); return r * 2.6 / Math.min(1, aspect) * 1.04; };
  // Eases the camera to a new pose; instant when the user prefers reduced motion.
  let goal = null;
  function moveTo(next) {
    const from = { M: state.M.slice(), target: state.target.slice(), dist: state.dist, panx: state.panx, pany: state.pany }, to = { M: state.M, target: state.target, dist: state.dist, ...(animation ? goal : null), panx: 0, pany: 0, ...next };
    goal = to;
    if (!state.dist || matchMedia("(prefers-reduced-motion: reduce)").matches) { Object.assign(state, to); refresh(); return; }
    const started = performance.now();
    animation = () => {
      const f = Math.min(1, (performance.now() - started) / 420), e = 1 - (1 - f) ** 3, mix = (a, b) => a + (b - a) * e;
      state.M = f < 1 ? orthonormal(from.M.map((v, i) => mix(v, to.M[i]))) || to.M : to.M;
      state.target = from.target.map((v, i) => mix(v, to.target[i])); state.dist = from.dist * (to.dist / from.dist) ** e; state.panx = mix(from.panx, 0); state.pany = mix(from.pany, 0);
      if (f >= 1) animation = null;
    };
    interact();
  }

  // ---------- drawing ----------
  const gizmo = document.createElement("canvas"); gizmo.width = gizmo.height = 128; gizmo.className = "orientation-gizmo"; gizmo.setAttribute("aria-hidden", "true");
  const tooltip = document.createElement("div"); tooltip.className = "scene-tooltip"; tooltip.hidden = true;
  canvas.parentNode.append(gizmo, tooltip);
  const gc = gizmo.getContext("2d");
  function drawGizmo() {
    const C = 64, L = 42, M = state.M; gc.clearRect(0, 0, 128, 128);
    const ends = [[1, 0, 0, "L"], [-1, 0, 0, "R"], [0, 1, 0, "P"], [0, -1, 0, "A"], [0, 0, 1, "S"], [0, 0, -1, "I"]]
      .map((a) => ({ name: a[3], x: C + (M[0] * a[0] + M[1] * a[1] + M[2] * a[2]) * L, y: C - (M[3] * a[0] + M[4] * a[1] + M[5] * a[2]) * L, z: M[6] * a[0] + M[7] * a[1] + M[8] * a[2] })).sort((a, b) => a.z - b.z);
    gc.font = "600 17px system-ui"; gc.textAlign = "center"; gc.textBaseline = "middle"; gc.lineWidth = 2;
    for (const e of ends) {
      const alpha = 0.35 + 0.6 * (e.z * 0.5 + 0.5);
      gc.strokeStyle = `rgba(190,205,214,${alpha * 0.6})`; gc.beginPath(); gc.moveTo(C, C); gc.lineTo(C + (e.x - C) * 0.72, C + (e.y - C) * 0.72); gc.stroke();
      gc.fillStyle = `rgba(226,234,238,${alpha})`; gc.fillText(e.name, e.x, e.y);
    }
  }
  const target = { texture: null, frame: null, w: 0, h: 0 };
  function resizeTarget(w, h) {
    if (target.w === w && target.h === h) return;
    if (target.texture) { gl.deleteTexture(target.texture); gl.deleteFramebuffer(target.frame); }
    target.texture = gl.createTexture(); gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, target.texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    for (const [p, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, p, v);
    target.frame = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, target.frame);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target.texture, 0);
    target.w = w; target.h = h; samples = 0;
  }
  function render(now) {
    scheduled = false;
    if (disposed || !active || !canvas.clientWidth || !canvas.clientHeight || gl.isContextLost()) return;
    if (!state.dist) state.dist = fitDistance(radius * 0.82);
    animation?.();
    // Interaction trades resolution for frame rate, from the measured time between frames.
    const moving = interacting || !!animation, gap = now - lastFrame; lastFrame = now;
    if (moving && gap > 0 && gap < 1000) scale = Math.max(0.25, Math.min(1, scale * (gap > 40 ? 0.8 : gap > 24 ? 0.94 : gap < 18 ? 1.05 : 1)));
    if (moving) samples = 0;
    const ratio = Math.min(devicePixelRatio || 1, 2), w = Math.max(1, Math.round(canvas.clientWidth * ratio)), h = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const factor = moving ? scale : 1; resizeTarget(Math.max(1, Math.round(w * factor)), Math.max(1, Math.round(h * factor)));
    buildShade();

    const u = trace.at; gl.useProgram(trace.program); gl.bindVertexArray(vao);
    [volume, segmentation, selection, pulpTexture, shade].forEach((t, unit) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_3D, t.handle); });
    gl.uniform1i(u("vol"), 0); gl.uniform1i(u("seg"), 1); gl.uniform1i(u("sel"), 2); gl.uniform1i(u("pulp"), 3); gl.uniform1i(u("shade"), 4);
    gl.uniform3f(u("half_"), ...half); gl.uniform3f(u("voxel"), spacing[2], spacing[1], spacing[0]); gl.uniform3f(u("target"), ...state.target);
    gl.uniformMatrix3fv(u("R"), false, state.M); gl.uniform2f(u("size"), target.w, target.h);
    const [jx, jy] = [halton(samples + 1, 2) - 0.5, halton(samples + 1, 3) - 0.5];
    gl.uniform2f(u("jitter"), samples ? jx : 0, samples ? jy : 0); gl.uniform1f(u("seed"), samples); gl.uniform1f(u("quality"), moving ? 0 : 1);
    const f = source.fov; gl.uniform4f(u("fov"), f ? (f.center[0] + 0.5) * spacing[2] - half[0] : 0, f ? (f.center[1] + 0.5) * spacing[1] - half[1] : 0, f ? f.radius * spacing[2] - 0.8 : 0, 0);
    gl.uniform1f(u("dist"), state.dist); gl.uniform1f(u("panx"), state.panx); gl.uniform1f(u("pany"), state.pany); gl.uniform1f(u("thr"), state.thr);
    gl.uniform1f(u("ctx"), state.ctx); gl.uniform1f(u("shell"), state.shell); gl.uniform1f(u("showPulp"), state.pulp); gl.uniform1f(u("showCanal"), state.canal); gl.uniform1f(u("canalSide"), state.canalSide);
    gl.uniform1i(u("mode"), state.mode); gl.uniform1i(u("hasSeg"), anatomy ? 1 : 0); gl.uniform1i(u("hasPulp"), anatomy?.pulp ? 1 : 0); gl.uniform1i(u("selected"), state.sel ? 1 : 0); gl.uniform1i(u("allTeeth"), state.allTeeth);
    // A selected tooth on its own keeps its natural colour; among others it is tinted.
    gl.uniform1f(u("tint"), !state.marked || (state.sel && !state.allTeeth) ? 0 : 0.6);
    gl.uniform1i(u("hovering"), state.hov && state.hov !== state.marked ? 1 : 0); gl.uniform1i(u("hideUpper"), state.hideUpper); gl.uniform1i(u("hideLower"), state.hideLower); gl.uniform3f(u("selColor"), ...state.color);
    if (anatomy) { const { shape: s, ratio: r } = anatomy.grid; gl.uniform3f(u("segScale"), 1 / r[2], 1 / r[1], 1 / r[0]); gl.uniform3f(u("segN"), s[2], s[1], s[0]); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.frame); gl.viewport(0, 0, target.w, target.h);
    if (samples) { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); }
    gl.drawArrays(gl.TRIANGLES, 0, 3); gl.disable(gl.BLEND); samples++;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h); gl.useProgram(show.program);
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, target.texture); gl.uniform1i(show.at("image"), 5); gl.uniform2f(show.at("size"), w, h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (samples <= 1) drawGizmo();
    if (animation || (!interacting && samples < SAMPLES)) schedule();
  }
  function schedule() { if (!scheduled && !disposed && active) { scheduled = true; requestAnimationFrame(render); } }
  function refresh() { samples = 0; schedule(); }
  function interact() { interacting = true; clearTimeout(idleTimer); idleTimer = setTimeout(() => { interacting = false; refresh(); }, 140); schedule(); }

  // ---------- picking ----------
  // Same ray as the shader. Returns the first visible tooth, 0 for other tissue, -1 for empty space.
  function pick(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return -1;
    const u = ((clientX - rect.left) / rect.width) * 2 - 1, v = 1 - ((clientY - rect.top) / rect.height) * 2;
    const d = [u * rect.width / rect.height, v, -2.6], length = Math.hypot(...d);
    const rd = rotate(d.map((n) => n / length)), offset = rotate([state.panx, state.pany, state.dist]), ro = state.target.map((n, i) => n + offset[i]);
    let t0 = 0, t1 = Infinity;
    for (let i = 0; i < 3; i++) { const a = (-half[i] - ro[i]) / rd[i], b = (half[i] - ro[i]) / rd[i]; t0 = Math.max(t0, Math.min(a, b)); t1 = Math.min(t1, Math.max(a, b)); }
    if (!(t1 > t0)) return -1;
    const limit = state.thr * 255, faded = state.sel || state.allTeeth;
    let surface = -1, dense = false;
    for (let t = t0; t <= t1; t += 0.2) {
      // Tooth fields end slightly inside the enamel surface, so look 1.5 mm past the first hit.
      if (surface >= 0 && t > surface + 1.5) return 0;
      const full = [0, 1, 2].map((i) => (ro[i] + rd[i] * t + half[i]) / spacing[2 - i] - 0.5), [i, j, k] = full.map((n, a) => Math.min([x, y, z][a] - 1, Math.max(0, Math.round(n))));
      const id = anatomy ? anatomy.toothAt(k, j, i) : 0, hidden = anatomy && (state.hideUpper || state.hideLower) && isHidden(k, j, i);
      if (hidden) continue;
      const solid = density[((k >> 1) * pick2[1] + (j >> 1)) * pick2[0] + (i >> 1)] >= limit;
      if (id && (surface >= 0 || solid)) return id;
      if (solid) { dense = true; if (surface < 0 && !faded) surface = t; }
    }
    return dense ? 0 : -1;
  }
  function isHidden(k, j, i) {
    const { shape: s, ratio: r } = anatomy.grid, at = [k, j, i].map((n, a) => Math.min(s[a] - 1, Math.round(n / r[a]))), up = anatomy.upper[(at[0] * s[1] + at[1]) * s[2] + at[2]] > 127;
    return up ? state.hideUpper : state.hideLower;
  }

  // Writes the selected (red) and hovered (green) tooth fields into the selection texture.
  const painted = [0, 0];
  let marks = null;
  function mark(channel, id) {
    if (!anatomy || painted[channel] === id) return;
    const { shape: [, Y, X] } = anatomy.grid;
    for (const next of [painted[channel], id]) {
      const field = anatomy.tooth(next)?.field; if (!field) continue;
      const [oz, oy, ox] = field.origin, [sz, sy, sx] = field.shape, part = new Uint8Array(field.data.length * 2);
      for (let k = 0, q = 0; k < sz; k++) for (let j = 0; j < sy; j++) for (let i = 0; i < sx; i++, q++) {
        const p = (((oz + k) * Y + oy + j) * X + ox + i) * 2;
        marks[p + channel] = next === id ? field.data[q] : 0; part[q * 2] = marks[p]; part[q * 2 + 1] = marks[p + 1];
      }
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_3D, selection.handle);
      gl.texSubImage3D(gl.TEXTURE_3D, 0, ox, oy, oz, sx, sy, sz, gl.RG, gl.UNSIGNED_BYTE, part);
    }
    painted[channel] = id;
  }

  // ---------- input ----------
  const pointers = new Map();
  let gesture = null, hoverFrame = 0;
  function setHover(id, event) {
    const next = id > 0 ? id : 0;
    if (next !== state.hov) { state.hov = next; if (next !== state.marked) mark(1, next); refresh(); callbacks.onHover?.(next); }
    const text = next && next !== state.marked ? callbacks.label?.(next) : "";
    tooltip.hidden = !text || !event;
    if (text && event) {
      const rect = canvas.parentNode.getBoundingClientRect();
      tooltip.textContent = text; tooltip.style.left = `${event.clientX - rect.left + 14}px`; tooltip.style.top = `${event.clientY - rect.top + 12}px`;
    }
    canvas.style.cursor = next ? "pointer" : "";
  }
  canvas.addEventListener("contextmenu", (event) => event.preventDefault(), { signal });
  canvas.addEventListener("pointerdown", (event) => {
    if (!active) return;
    canvas.setPointerCapture(event.pointerId); animation = null;
    pointers.set(event.pointerId, [event.clientX, event.clientY]);
    if (pointers.size === 1) gesture = { x: event.clientX, y: event.clientY, moved: false, pan: event.button !== 0 || event.shiftKey };
    else gesture = { moved: true, pinch: Math.hypot(...[0, 1].map((i) => [...pointers.values()][0][i] - [...pointers.values()][1][i])) };
    tooltip.hidden = true;
  }, { signal });
  canvas.addEventListener("pointermove", (event) => {
    if (!active) return;
    if (!pointers.has(event.pointerId)) {
      if (event.pointerType !== "mouse" || !anatomy) return;
      cancelAnimationFrame(hoverFrame);
      hoverFrame = requestAnimationFrame(() => setHover(pick(event.clientX, event.clientY), event));
      return;
    }
    const previous = pointers.get(event.pointerId); pointers.set(event.pointerId, [event.clientX, event.clientY]);
    if (!gesture) return;
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()], span = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (gesture.pinch) zoom(gesture.pinch / span);
      gesture.pinch = span; return;
    }
    if (!gesture.moved && Math.hypot(event.clientX - gesture.x, event.clientY - gesture.y) < 5) return;
    gesture.moved = true;
    const dx = event.clientX - previous[0], dy = event.clientY - previous[1];
    if (gesture.pan) { const k = 2 * state.dist / 2.6 / canvas.clientHeight; state.panx -= dx * k; state.pany += dy * k; }
    else spin(-dx * 0.008, -dy * 0.008);
    interact();
  }, { signal });
  const release = (event) => {
    if (!pointers.has(event.pointerId)) return;
    pointers.delete(event.pointerId);
    if (gesture && !gesture.moved && !pointers.size && event.type === "pointerup" && anatomy) callbacks.onPick?.(pick(event.clientX, event.clientY));
    if (!pointers.size) gesture = null;
  };
  canvas.addEventListener("pointerup", release, { signal });
  canvas.addEventListener("pointercancel", release, { signal });
  canvas.addEventListener("pointerleave", () => { cancelAnimationFrame(hoverFrame); if (!pointers.size) setHover(0); }, { signal });
  const zoom = (factor) => { animation = null; state.dist = Math.max(8, Math.min(radius * 8, state.dist * factor)); interact(); };
  canvas.addEventListener("wheel", (event) => { if (!active) return; event.preventDefault(); zoom(Math.exp(event.deltaY * 0.001)); }, { signal, passive: false });
  canvas.addEventListener("keydown", (event) => {
    const views = { 1: "front", 2: "back", 3: "left", 4: "right", 5: "top", 6: "bottom" }, turn = { ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.12], ArrowDown: [0, -0.12] };
    if (views[event.key]) setView(views[event.key]);
    else if (turn[event.key]) { event.preventDefault(); spin(...turn[event.key]); interact(); }
    else if (event.key === "+" || event.key === "=") zoom(0.88);
    else if (event.key === "-") zoom(1.14);
  }, { signal });
  const observer = new ResizeObserver(refresh); observer.observe(canvas);

  const toWorld = (zyx) => [2, 1, 0].map((a, i) => (zyx[a] + 0.5) * spacing[a] - half[i]);
  function setView(name) { if (VIEWS[name]) moveTo({ M: VIEWS[name].slice() }); }
  function fit() { moveTo({ target: [0, 0, 0], dist: fitDistance(radius * 0.82) }); }
  // center/size in full-resolution voxels (z,y,x). outward: [x, y] direction to look from.
  function focus(center, size, outward) {
    const length = outward ? Math.hypot(...outward) : 0, next = { target: toWorld(center), dist: fitDistance(Math.max(...size.map((n, a) => n * spacing[a])) * 0.62) };
    if (length > 1e-6) { const [a, b] = outward.map((n) => n / length); next.M = [-b, a, 0, 0, 0, 1, a, b, 0]; }
    moveTo(next);
  }
  schedule();
  return {
    draw: refresh, setView, fit, focus, pick, get state() { return state; },
    get settled() { return !scheduled && samples >= SAMPLES; },
    setMode(mode) { state.mode = mode === "mip" ? 1 : 0; refresh(); },
    configure(options) { Object.assign(state, options); refresh(); },
    setAnatomy(next) {
      anatomy = next; painted[0] = painted[1] = 0; state.hov = 0; marks = null;
      if (!next) { segmentation.replace([1, 1, 1], new Uint8Array(4)); selection.replace([1, 1, 1], new Uint8Array(2)); pulpTexture.replace([1, 1, 1], new Uint8Array(1)); refresh(); return; }
      const [Z, Y, X] = next.grid.shape, n = Z * Y * X, rgba = new Uint8Array(n * 4);
      for (let p = 0, q = 0; p < n; p++, q += 4) { rgba[q] = next.any[p]; rgba[q + 1] = next.canal[p]; rgba[q + 2] = next.hard[p]; rgba[q + 3] = next.upper[p]; }
      segmentation.replace([X, Y, Z], rgba); marks = new Uint8Array(n * 2); selection.replace([X, Y, Z], marks);
      if (next.pulp) { const [a, b, c] = next.pulp.shape; pulpTexture.replace([c, b, a], next.pulp.data); } else pulpTexture.replace([1, 1, 1], new Uint8Array(1));
      if (state.marked) mark(0, state.marked);
      refresh();
    },
    setSelection(id, hex) {
      if (id && id === state.hov) { state.hov = 0; mark(1, 0); }
      mark(0, id || 0); state.marked = id || 0;
      if (hex) state.color = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
      refresh();
    },
    setHover(id) { setHover(id); },
    setActive(value) { active = value; if (!value) { pointers.clear(); gesture = null; tooltip.hidden = true; } refresh(); },
    dispose() {
      disposed = true; events.abort(); observer.disconnect(); clearTimeout(idleTimer); cancelAnimationFrame(hoverFrame);
      gizmo.remove(); tooltip.remove();
      textures.forEach((t) => gl.deleteTexture(t)); if (target.texture) { gl.deleteTexture(target.texture); gl.deleteFramebuffer(target.frame); }
      gl.deleteBuffer(triangle); gl.deleteVertexArray(vao); programs.forEach((p) => gl.deleteProgram(p));
    },
  };
}

// ---------- helpers ----------
const halton = (index, base) => { let f = 1, r = 0; while (index) { f /= base; r += f * (index % base); index = Math.floor(index / base); } return r; };
function orthonormal(m) {
  const norm = (v) => { const l = Math.hypot(...v); return l > 1e-4 ? v.map((n) => n / l) : null; }, z = norm(m.slice(6)); if (!z) return null;
  const y0 = m.slice(3, 6), d = y0[0] * z[0] + y0[1] * z[1] + y0[2] * z[2], y = norm(y0.map((n, i) => n - d * z[i])); if (!y) return null;
  return [y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0], ...y, ...z];
}
// Half-float encodings of (value - LOW) / SPAN clamped to 0..1.5, for every int16 value.
function halfFloatTable() {
  const table = new Uint16Array(65536), f = new Float32Array(1), u = new Uint32Array(f.buffer);
  for (let i = 0; i < 65536; i++) {
    f[0] = Math.max(0, Math.min(1.5, (i - 32768 - LOW) / SPAN));
    const e = (u[0] >>> 23) - 112;
    table[i] = e <= 0 ? 0 : (e << 10) | ((u[0] & 0x7fffff) >> 13);
  }
  return table;
}
function blur(data, [X, Y, Z], r) {
  let from = data, to;
  for (const [n, stride] of [[X, 1], [Y, X], [Z, X * Y]]) {
    to = new Float32Array(data.length);
    for (let p = 0; p < data.length; p++) { const c = Math.floor(p / stride) % n; let s = 0; for (let d = -r; d <= r; d++) if (c + d >= 0 && c + d < n) s += from[p + d * stride]; to[p] = s / (2 * r + 1); }
    from = to;
  }
  return from;
}
