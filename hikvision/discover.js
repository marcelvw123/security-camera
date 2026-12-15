'use strict';
// Validate advertised tracks without opening playback sessions or decoding encrypted frames.
const { RtspClient } = require('./rtsp');
const fs = require('node:fs');

async function discover(urls) {
  const tracks = [];
  const deadline = Date.now() + 10000;
  for (const [channel, url] of urls) {
    if (Date.now() >= deadline) return { tracks, partial: true };
    const client = new RtspClient(url, {timeout: 1800});
    client.on('error', () => {}); // Pending requests also reject on disconnect.
    try {
      const {body} = await client.describe();
      const sdp = body.toString('utf8');
      if (/^m=video\s/im.test(sdp)) {
        const codec = /^a=rtpmap:\d+\s+(H264|H265|HEVC|JPEG|MP4V-ES)\//im.exec(sdp);
        tracks.push([channel, codec ? codec[1].toUpperCase() : 'video']);
      }
    } catch (err) {
      if (/^RTSP (authentication failed|401)/.test(err.message) || err.rtspStatus === 403) {
        return {error: 'access'};
      }
      if (['ECONNREFUSED','ENETUNREACH','EHOSTUNREACH','ENOTFOUND'].includes(err.code)) {
        return tracks.length ? {tracks, partial:true} : {error:'unreachable'};
      }
    } finally {
      client.stop();
      client.socket?.destroy();
    }
  }
  return {tracks};
}

if (require.main === module) {
  discover(JSON.parse(fs.readFileSync(0, 'utf8')))
    .then(result => process.stdout.write(JSON.stringify(result)))
    .catch(() => { process.exitCode = 1; });
}
module.exports = {discover};
