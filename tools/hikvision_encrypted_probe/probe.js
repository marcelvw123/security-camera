'use strict';
// Diagnostic only: decrypt one H.264 stream and count decoded frames without saving video.
const {RtspClient} = require('./vendor/rtsp');
const {HikDecryptor} = require('./vendor/hikcrypt');
const {spawn} = require('child_process');
const readline = require('readline');
const startCode = Buffer.from([0,0,0,1]);
async function prompt(label, secret=false) {
  if (!process.stdin.isTTY) throw new Error('Run this test in an interactive terminal.');
  if (!secret) { const rl=readline.createInterface({input:process.stdin,output:process.stdout}); return new Promise(r=>rl.question(label, answer=>{rl.close(); r(answer.trim());})); }
  process.stdout.write(label); process.stdin.setRawMode(true); process.stdin.resume();
  return new Promise((resolve,reject)=>{let value='';function end(){process.stdin.off('data',onData);process.stdin.setRawMode(false);process.stdin.pause();process.stdout.write('\n');}function onData(buf){for(const ch of buf.toString('utf8')) {if(ch==='\u0003'){end();return reject(new Error('Cancelled'));}if(ch==='\r'||ch==='\n'){end();return resolve(value);}if(ch==='\u007f'||ch==='\b')value=value.slice(0,-1);else if(ch>=' ')value+=ch;}}process.stdin.on('data',onData);});
}
async function main(){
 const host=await prompt('DVR address: '); if(!/^[a-zA-Z0-9.-]+$/.test(host)) throw new Error('Invalid DVR address');
 const channel=await prompt('Channel number (e.g. 2): '); if(!/^(?:[1-9]|1[0-6])$/.test(channel)) throw new Error('Channel must be 1 to 16');
 const stream=await prompt('Stream (1 = main, 2 = sub): '); if(!/^[12]$/.test(stream)) throw new Error('Stream must be 1 or 2');
 const username=await prompt('DVR username: '); const password=await prompt('DVR password: ',true); const key=await prompt('DVR verification code: ',true);
 if(!username||!password||!key||Buffer.byteLength(key)>16) throw new Error('Credentials and a verification code up to 16 bytes are required');
 const client=new RtspClient(`rtsp://${host}:554/Streaming/Channels/${channel}0${stream}`,{username,password});
 const decryptor=new HikDecryptor(key); let count=0; let stderr=''; let closing=false; let ff;
 const done=new Promise((resolve,reject)=>{
  client.on('sdp',info=>{ff=spawn('ffmpeg',['-hide_banner','-loglevel','error','-f','h264','-i','pipe:0','-map','0:v:0','-an','-f','null','-','-progress','pipe:2'],{stdio:['pipe','ignore','pipe']});ff.on('error',()=>reject(new Error('Unable to run ffmpeg')));ff.stdin.on('error',()=>{});ff.stderr.on('data',b=>{stderr=(stderr+b.toString()).slice(-16000)});ff.on('close',code=>{const matches=[...stderr.matchAll(/frame=\s*(\d+)/g)];const frames=matches.length?Number(matches.at(-1)[1]):0;resolve({frames,nals:count,decrypted:decryptor.decrypted,flagged:decryptor.sawFlag,ffmpegExit:code});});for(const nal of [info.sps,info.pps])if(nal)ff.stdin.write(Buffer.concat([startCode,nal]));});
  client.on('nal',(nal,ts,flagged)=>{if(!ff||!ff.stdin.writable||closing)return;const plain=decryptor.process(nal,flagged);count++;if(!ff.stdin.write(Buffer.concat([startCode,plain]))) {closing=true;client.stop();ff.stdin.end();}});
  client.on('error',err=>{if(!closing){closing=true;if(ff)ff.stdin.end();reject(new Error('RTSP stream failed: '+err.message));}});
  client.on('close',()=>{if(ff && !closing){closing=true;ff.stdin.end();}});
 });
 const timer=setTimeout(()=>{closing=true;client.stop();if(ff)ff.stdin.end();},15000);
 try {await client.start();console.log('Reading encrypted stream for up to 15 seconds...');const result=await done;console.log(JSON.stringify(result));if(result.frames<1||result.decrypted<1)process.exitCode=1;}
 finally{clearTimeout(timer);client.stop();if(ff && ff.exitCode===null){ff.stdin.end();setTimeout(()=>ff.kill('SIGTERM'),2000).unref();}}
}
main().catch(()=>{console.error('The stream test failed. Check connectivity, channel, credentials and codec.');process.exitCode=1;});
