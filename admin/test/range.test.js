import test from 'node:test';
import assert from 'node:assert/strict';
import {parseRange} from '../range.js';
test('supports full, open-ended and suffix ranges used by video players',()=>{
 assert.equal(parseRange(undefined,100),null);
 assert.deepEqual(parseRange('bytes=10-19',100),{start:10,end:19});
 assert.deepEqual(parseRange('bytes=90-',100),{start:90,end:99});
 assert.deepEqual(parseRange('bytes=-10',100),{start:90,end:99});
 assert.deepEqual(parseRange('bytes=95-999',100),{start:95,end:99});
});
test('rejects invalid, out-of-bounds and multi-part ranges',()=>{
 for(const h of ['bytes=100-','bytes=9-8','bytes=-0','bytes=-','bytes=1-2,4-5','other=0-1','bytes=999999999999999999-']) assert.equal(parseRange(h,100),false,h);
});
