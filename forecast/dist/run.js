function predictFrozen(model){
 const x=model.features
 const linear=p=>x.reduce((sum,v,i)=>sum+(v-p.mean[i])/p.scale[i]*p.coef[i],p.intercept)
 const tree=t=>{
  let i=0
  while(t.left[i]!==-1)i=Math.fround(x[t.feature[i]])<=t.threshold[i]?t.left[i]:t.right[i]
  return t.value[i]
 }
 const g=model.boost
 const parts=[x[0],x[1],linear(model.ridge),model.extra.reduce((sum,t)=>sum+tree(t),0)/model.extra.length,linear(model.huber),g.base+g.rate*g.trees.reduce((sum,t)=>sum+tree(t),0)]
 if(parts.some((v,i)=>!Number.isFinite(v)||Math.abs(v-model.components[i])>1e-6))throw Error('snapshot mismatch')
 const mix=w=>parts.reduce((sum,v,i)=>sum+v*w[i],0)
 return [mix(model.adaptive),mix(model.equal),parts[1]]
}
if(typeof document!=='undefined'){
 const run=document.getElementById('runModel'),result=document.getElementById('computed')
 run.onclick=async()=>{
  try{
   const model=await (await fetch('weights.json')).json()
   const predictions=predictFrozen(model)
   result.textContent=predictions[+document.getElementById('blend').value].toFixed(2)+'M hours'
  }catch{result.textContent='Could not verify the model snapshot. Please reload.'}
 }
 document.getElementById('blend').onchange=()=>run.click()
}
