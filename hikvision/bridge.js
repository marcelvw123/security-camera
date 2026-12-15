'use strict';
// Receives secrets on stdin, decrypts one H.264 stream, emits JPEG frames on stdout.
const readline = require('readline');
const {spawn} = require('child_process');
const {RtspClient} = require('./rtsp');
const {HikDecryptor} = require('./hikcrypt');
const input = readline.createInterface({input:process.stdin, terminal:false});
let client, decoder, stopped=false;
function stop(){if(stopped)return; stopped=true; if(client)client.stop(); if(decoder){decoder.stdin.end();setTimeout(()=>decoder.kill('SIGKILL'),1500).unref();}}
process.on('SIGTERM',stop); process.stdout.on('error',stop);
input.once('line',line=>{
 input.close(); let cfg; try {cfg=JSON.parse(line);} catch (_) {process.exitCode=1;return;}
 const key=new HikDecryptor(cfg.verification_code);
 client=new RtspClient(cfg.url,{timeout:10000});
 client.on('sdp',d=>{
  if(!/^a=rtpmap:\d+\s+H264\/90000/im.test(d.raw)){console.error('Encrypted camera requires an H.264 stream');stop();return;}
  const sampleFps = Number(cfg.sample_fps);
  const sampling = Number.isInteger(sampleFps) && sampleFps > 0 && sampleFps <= 5;
  const decoderArgs = ['-hide_banner','-loglevel','error',
    ...(sampling ? ['-threads','1'] : []), '-f','h264','-i','pipe:0','-an',
    ...(sampling ? ['-vf', `fps=${sampleFps}`, '-threads','1'] : []),
    '-c:v','mjpeg','-q:v','5','-f','image2pipe','pipe:1'];
  decoder=spawn('ffmpeg',decoderArgs,{stdio:['pipe','pipe','ignore']});
  decoder.on('error',()=>{console.error('Camera decoder unavailable');stop();}); decoder.on('close',()=>{stop();process.exitCode=1;});
  decoder.stdin.on('error',stop); decoder.stdout.pipe(process.stdout);
  for(const nal of [d.sps,d.pps]) if(nal) decoder.stdin.write(Buffer.concat([Buffer.from([0,0,0,1]),nal]));
 });
 client.on('nal',(nal,ts,flag)=>{if(stopped||!decoder||!decoder.stdin.writable)return;const data=key.process(nal,flag);if(!decoder.stdin.write(Buffer.concat([Buffer.from([0,0,0,1]),data]))){client.socket.pause();decoder.stdin.once('drain',()=>{if(!stopped)client.socket.resume();});}});
 client.on('error',()=>{console.error('Encrypted camera connection failed');stop();process.exitCode=1;});
 client.on('close',()=>{stop();});
 client.start().catch(()=>{console.error('Encrypted camera connection failed');stop();process.exitCode=1;});
});
