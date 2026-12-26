import fs from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import {spawn} from 'node:child_process';
const [binary,weights,evidence,mode='full']=process.argv.slice(2);
if(!evidence||!['full','admission'].includes(mode))throw new Error('Usage: node protocol_test.mjs BINARY SBS NEW_EVIDENCE [full|admission]');
await fs.mkdir(evidence);
const log=await fs.open(path.join(evidence,'events.jsonl'),'wx'),checks=[],clients=[];
function check(name,pass,details={}){const c={name,pass:!!pass,...details};checks.push(c);console.log(JSON.stringify(c));}
function client(){
  const child=spawn(binary,['--weights',weights,'--threads','2','--context','2048','--prefill','4','--packed-q4','1','--tasks','1','--ndjson']);
  child.stdin.on('error',()=>{});child.stderr.on('data',c=>log.write(JSON.stringify({pid:child.pid,stderr:String(c)})+'\n'));
  const events=[],waiters=[];const lines=readline.createInterface({input:child.stdout});
  lines.on('line',line=>{
    const e=JSON.parse(line);events.push(e);log.write(JSON.stringify({pid:child.pid,...e})+'\n');
    for(let i=waiters.length-1;i>=0;--i)if(waiters[i].predicate(e)){const w=waiters.splice(i,1)[0];clearTimeout(w.timer);w.resolve(e);}
  });
  const exit=new Promise(resolve=>child.on('close',(code,signal)=>resolve({code,signal})));
  const wait=predicate=>new Promise((resolve,reject)=>{
    const prior=events.find(predicate);if(prior){resolve(prior);return;}
    const w={predicate,resolve,reject};w.timer=setTimeout(()=>{waiters.splice(waiters.indexOf(w),1);reject(new Error('Protocol event timeout'));},15000);waiters.push(w);
  });
  child.on('error',e=>{for(const w of waiters){clearTimeout(w.timer);w.reject(e);}waiters.length=0;});
  const send=j=>child.stdin.write(JSON.stringify(j)+'\n');
  const c={child,events,lines,exit,wait,send};clients.push(c);return c;
}
const terminal=id=>e=>e.id===id&&['done','error','info','history','cancel'].includes(e.event);
try {
  const c=client();await c.wait(e=>e.event==='ready');
  c.send({op:'generate',id:'reuse',session:7,prompt:'Hello'});
  const malformed=await c.wait(terminal('reuse'));
  const offset=c.events.length;c.send({op:'info',id:'reuse'});
  const retried=await c.wait(e=>c.events.indexOf(e)>=offset&&e.id==='reuse');
  check('malformed session rejected and ID reusable',malformed.code==='input'&&retried.event==='info',{malformed,retried});
  c.child.stdin.end();check('admission test clean exit',(await c.exit).code===0);
  if(mode==='full'){
    const q=client();await q.wait(e=>e.event==='ready');
    q.send({op:'generate',id:'active',session:'A',prompt:'Write a two thousand word science fiction story.',output:512});
    await q.wait(e=>e.id==='active'&&e.event==='delta');
    q.send({op:'generate',id:'queued-deadline',session:'D',prompt:'Hello',deadline_ms:1});
    q.send({op:'generate',id:'queued-cancel',session:'C',prompt:'Hello'});
    for(let i=0;i<6;++i)q.send({op:'info',id:'fill-'+i});
    q.send({op:'info',id:'overflow'});
    q.send({op:'info',id:'active'});
    const overflow=await q.wait(terminal('overflow'));
    const duplicate=await q.wait(e=>e.id==='active'&&e.event==='error');
    check('actual queue bound rejects ninth pending job',overflow.code==='queue_full');
    check('active ID collision rejected',duplicate.code==='request_busy');
    q.send({op:'cancel',id:'cancel-queued',target:'queued-cancel'});
    const ack=await q.wait(terminal('cancel-queued'));check('queued cancellation acknowledged',ack.found===true);
    await new Promise(r=>setTimeout(r,20));q.send({op:'cancel',id:'cancel-active',target:'active'});
    await q.wait(e=>e.id==='active'&&e.event==='done');
    const deadline=await q.wait(terminal('queued-deadline')),cancelled=await q.wait(terminal('queued-cancel'));
    check('deadline includes time in queue',deadline.status==='deadline'&&deadline.committed===false);
    check('queued cancel does not execute or commit',cancelled.status==='cancelled'&&cancelled.committed===false);
    q.send({op:'history',id:'history-C',session:'C'});
    const history=await q.wait(terminal('history-C'));check('queued cancelled session remains empty',history.turns.length===0);
    q.child.stdin.write('x'.repeat(131073)+'\n');
    const oversized=await q.wait(e=>e.event==='error'&&e.message.includes('128 KiB'));
    check('oversized input rejected before parsing',oversized.code==='input');
    q.child.stdin.end('{"op":"info"');
    const partial=await q.wait(e=>e.event==='error'&&e.message.includes('Incomplete input'));
    check('partial EOF explicitly reported',partial.code==='input');check('EOF drains bounded work',(await q.exit).code===0);
    const slow=client();await slow.wait(e=>e.event==='ready');slow.lines.close();slow.child.stdout.pause();
    const start=performance.now();
    const frame=JSON.stringify({op:'invalid',id:'slow'})+'\n';
    slow.child.stdin.end(frame.repeat(16000));
    const timeout=setTimeout(()=>slow.child.kill('SIGKILL'),5000);
    const stopped=await slow.exit;clearTimeout(timeout);
    check('stalled stdout fails boundedly without hanging',stopped.code===1&&stopped.signal===null,{...stopped,elapsedMs:performance.now()-start});
  }
} catch(e){check('protocol harness completed',false,{error:e.stack});}
finally {
  for(const c of clients)if(c.child.exitCode===null&&c.child.signalCode===null){c.child.kill('SIGTERM');await c.exit;}
  await log.close();await fs.writeFile(path.join(evidence,'result.json'),JSON.stringify({checks,status:checks.every(c=>c.pass)?'PASS':'FAIL'},null,2));
}
process.exitCode=checks.every(c=>c.pass)?0:1;
