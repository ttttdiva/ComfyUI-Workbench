const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function setup(text = '', imageFixture = [], downloadFixture = false) {
  let clicks = 0;
  let overlayCount=downloadFixture?.overlayCount||0,createdTabs=0;
  const events = [];
  let selectedMode = !downloadFixture?.modeMenu, modeClicks = 0;
  let shareOpen=false;
  const locator = {count:async()=>1,isVisible:async()=>true,press:async()=>{clicks++;}, click:async()=>{clicks++;},fill:async()=>{},waitFor:async()=>{
    if(downloadFixture?.prepareWaitError)throw downloadFixture.prepareWaitError;
  }};
  const imageState = {complete:true,visible:true,width:1024,height:559,...(typeof downloadFixture==='object'?downloadFixture:{})};
  const generatedImage = {...locator,evaluate:async()=>imageState,click:async()=>{events.push('open-image');if(imageState.clickTimeout)throw Error('locator deadline exceeded');}};
  const copy = {...locator,isVisible:async()=>{events.push('copy-visible');return true;},click:async()=>events.push('copy')};
  const dialog = {...locator,isVisible:async()=>{events.push('dialog-visible');return true;},getByRole:()=>copy};
  const candidateScope = {all:async()=>imageFixture.map(image=>({...locator,evaluate:async fn=>fn({
    closest:()=>image.user ? {} : null,complete:image.complete??true,naturalWidth:image.width,naturalHeight:image.height,
    src:'https://example.test/generated.png',currentSrc:'https://example.test/generated.png',
    getBoundingClientRect:()=>({width:image.visible ? image.width : 0,height:image.visible ? image.height : 0})
  })}))};
  const main = {locator:()=>({allTextContents:async()=>downloadFixture?.userMessages||['chair']}),getByRole:(_role, options)=>{
    if(_role==='button')return {...locator,press:async()=>{shareOpen=true;events.push('share-enter');}};
    assert.match('Generated image: chair',options.name);
    return candidateScope;
  }};
  const tab = {id:'dedicated',url:async()=> 'https://gemini.google.com/app/test',markHandoff:async()=>{},
    capabilities:{get:async()=>({documentation:async()=>'',list:async()=>({id:'inventory',assets:downloadFixture?.assets||[]}),bundle:async options=>{
      events.push('bundle');assert.deepEqual(Array.from(options.assetIds),['generated']);
      return {assets:[{id:'generated',path:downloadFixture.assetPath,contentType:'image/png'}],failures:[]};
    }})},
    close:async()=>{},clipboard:{writeText:async()=>events.push('sentinel'),read:async()=>{
      if(imageState.clipboardError)throw imageState.clipboardError;
      return imageState.clipboardEntries || [];
    }},
    playwright:{domSnapshot:async()=>text,getByRole:(type,options)=>{
      if(downloadFixture?.chatStopLabel && type==='button' && typeof options?.name?.test==='function')return {
        count:async()=>options.name.test(downloadFixture.chatStopLabel)?1:0,
        click:async()=>events.push('stop-answer')
      };
      if(type==='dialog' && options?.name==='リクエストが多すぎます')return {
        count:async()=>overlayCount>0?1:0,isVisible:async()=>true,
        getByRole:()=>({...locator,press:async()=>{overlayCount--;events.push('dismiss');}})
      };
      if(downloadFixture?.modeMenu && options?.name==='画像の選択を解除')return {...locator,count:async()=>selectedMode?1:0};
      if(type==='menuitemcheckbox')return {...locator,click:async()=>{
        modeClicks++;events.push('mode-click');
        if(modeClicks===1){selectedMode=!!downloadFixture?.selectedAfterTimeout;throw Error('selector deadline exceeded');}
        selectedMode=true;
      }};
      if(downloadFixture && options?.name === '回答を停止')return {count:async()=>0};
      if(downloadFixture && type === 'img')return generatedImage;
      if(downloadFixture?.assets && type==='dialog')return {...locator,count:async()=>shareOpen?1:0,getByRole:()=>({all:async()=>[{...locator,evaluate:async fn=>fn({
        complete:true,naturalWidth:1024,naturalHeight:559,src:downloadFixture.dialogSource||'https://example.test/generated.png',
        currentSrc:downloadFixture.dialogSource||'https://example.test/generated.png',getBoundingClientRect:()=>({width:1024,height:559})
      })},{...locator,evaluate:async fn=>fn({src:'https://example.test/share-icon.svg'})}]})};
      if(downloadFixture && type === 'dialog')return dialog;
      if(downloadFixture && options?.name === '画像をコピー')return {...locator,click:async()=>{throw new Error('hidden inline copy must not be clicked');}};
      return type === 'main' ? main : locator;
    },getByText:()=>locator}};
  const emitted=[];
  const context = vm.createContext({cua:{createBrowserTab:async()=>{createdTabs++;return tab;}},Buffer,nodeRepl:{emitImage:async image=>emitted.push(image)}});
  vm.runInContext(fs.readFileSync(__dirname+'/driver.js','utf8'),context, {
    importModuleDynamically:vm.constants.USE_MAIN_CONTEXT_DEFAULT_LOADER
  });
  return {driver:context.studioBrowserImage,clicks:()=>clicks,events,imageState,emitted,createdTabs:()=>createdTabs};
}
test('本文中の案内語だけでは失敗にしない',async()=>{
  const {driver,clicks} = setup('リクエストが多すぎます');
  const reply = await driver.prepare({provider:'gemini',browserId:'2',runId:'run',outputDir:__dirname});
  assert.equal(reply.state,'ready');
  assert.equal(clicks(),0);
});
test('対象dialogは再表示ごとに閉じ同じprepareを再開する',async()=>{
  const {driver,events,createdTabs}=setup('',[],{overlayCount:3});
  const args={provider:'chatgpt',browserId:'1',runId:'run',outputDir:__dirname};
  for(let i=0;i<3;i++)assert.equal((await driver.prepare(args)).phase,'dismiss-overlay');
  assert.equal((await driver.prepare(args)).state,'ready');
  assert.equal(createdTabs(),1);assert.equal(events.filter(x=>x==='dismiss').length,3);
});
test('ChatGPT送信後の未表示は未送信と断定せず再送しない',async()=>{
  const fixture={userMessages:[]};const {driver,clicks}=setup('',[],fixture);
  await driver.prepare({provider:'chatgpt',browserId:'1',runId:'run',outputDir:__dirname});
  assert.equal((await driver.submit({prompt:'chair'})).phase,'submit-observation');const count=clicks();
  assert.equal((await driver.submit({prompt:'chair'})).phase,'submit-observation');assert.equal(clicks(),count);
  fixture.userMessages=['chair'];assert.equal((await driver.submit({prompt:'chair'})).state,'submitted');assert.equal(clicks(),count);
});
test('ChatGPT は assistant role 外の生成画像を完了として認識する',async()=>{
  const {driver} = setup('',[{width:1672,height:941,visible:true,user:false}]);
  await driver.prepare({provider:'chatgpt',browserId:'3',runId:'run',outputDir:__dirname});
  await driver.submit({prompt:'chair'});
  assert.equal((await driver.poll()).state,'complete');
});

test('ChatGPTの回答を停止が表示中は画像が読込済みでも生成中としキャンセルできる',async()=>{
  const {driver,events}=setup('- button "回答を停止"',[{width:1254,height:1254,visible:true}],{chatStopLabel:'回答を停止'});
  await driver.prepare({provider:'chatgpt',browserId:'2',runId:'run',outputDir:__dirname});
  await driver.submit({prompt:'chair'});
  assert.equal((await driver.poll()).state,'running');
  assert.equal((await driver.cancel()).state,'cancelled');
  assert.deepEqual(events,['stop-answer']);
});
test('ChatGPT は source画像、avatarサイズ、非表示画像を成果にしない',async()=>{
  const {driver} = setup('',[
    {width:1672,height:941,visible:true,user:true},
    {width:64,height:64,visible:true,user:false},
    {width:1672,height:941,visible:false,user:false}
  ]);
  await driver.prepare({provider:'chatgpt',browserId:'3',runId:'run',outputDir:__dirname});
  await driver.submit({prompt:'chair'});
  assert.equal((await driver.poll()).state,'running');
});
test('ChatGPT は複数画像を曖昧に選ばない',async()=>{
  const {driver} = setup('',[
    {width:1672,height:941,visible:true,user:false},{width:1672,height:941,visible:true,user:false}
  ]);
  await driver.prepare({provider:'chatgpt',browserId:'3',runId:'run',outputDir:__dirname});
  await driver.submit({prompt:'chair'});
  assert.equal((await driver.poll()).state,'running');
});
test('同じ専用タブから二重送信しない',async()=>{
  const {driver,clicks} = setup();
  assert.equal((await driver.prepare({provider:'gemini',browserId:'2',runId:'run',outputDir:__dirname})).state,'ready');
  assert.equal((await driver.submit({prompt:'chair'})).state,'submitted');
  const before = clicks();
  assert.equal((await driver.submit({prompt:'chair'})).code,'browser_duplicate_submit_prevented');
  assert.equal(clicks(),before);
});
test('相対パスはブラウザ操作前に拒否する',async()=>{
  const {driver,clicks} = setup();
  assert.equal((await driver.prepare({provider:'gemini',runId:'run',outputDir:'relative'})).code,'browser_invalid_path');
  assert.equal(clicks(),0);
});
test('Geminiですでに画像chipがあればToolsを再操作しない',async()=>{
  const {driver,clicks}=setup();
  const result=await driver.prepare({provider:'gemini',browserId:'1',runId:'run',outputDir:__dirname});
  assert.equal(result.state,'ready');assert.equal(clicks(),0);
});
test('prepare失敗は本文を出さず固定categoryを返す',async()=>{
  for(const [message,category] of [['privateWait is not a function','unsupported_api'],['private selector deadline exceeded','timeout'],['private strict mode violation','strict_mode']]){
    const {driver}=setup('',[],{prepareWaitError:new TypeError(message)});
    const result=await driver.prepare({provider:'gemini',browserId:'1',runId:'run',outputDir:__dirname});
    assert.equal(result.failure.subphase,'composer_ready');assert.equal(result.failure.category,category);
    assert.doesNotMatch(JSON.stringify(result),/private/);
  }
});
test('画像modeのtimeout後は選択結果を確認して必要な場合だけ再試行する',async()=>{
  for(const selectedAfterTimeout of [true,false]){
    const {driver,events}=setup('',[],{modeMenu:true,selectedAfterTimeout});
    assert.equal((await driver.prepare({provider:'gemini',browserId:'1',runId:'run',outputDir:__dirname})).state,'ready');
    assert.equal(events.filter(e=>e==='mode-click').length,selectedAfterTimeout?1:2);
  }
});
test('Gemini は非表示inline Copyを使わずライトボックスの表示を待ってコピーする',async()=>{
  const {driver,events} = setup('',[],true);
  await driver.prepare({provider:'gemini',browserId:'3',runId:'run',outputDir:__dirname});
  await driver.submit({prompt:'chair'});
  assert.equal((await driver.download()).phase,'image-dialog');
  assert.equal((await driver.download()).phase,'image-copy');
  assert.deepEqual(events,['sentinel','open-image','dialog-visible','copy-visible','copy']);
  await driver.download();
  assert.equal(events.filter(e=>e==='copy').length,1);
});
test('生成ラベルとCopyが存在しても未読込placeholderを完了にしない',async()=>{
  const {driver,imageState,events} = setup('',[],{complete:false,width:0,height:0});
  await driver.prepare({provider:'gemini',browserId:'1',runId:'run',outputDir:__dirname});
  await driver.submit({prompt:'chair'});
  assert.equal((await driver.poll()).state,'running');
  assert.equal((await driver.download()).state,'running');
  assert.deepEqual(events,[]);
  Object.assign(imageState,{complete:true,width:1024,height:559});
  assert.equal((await driver.poll()).state,'complete');
  assert.equal((await driver.download()).phase,'image-dialog');
});
test('画像clickのtimeout後は再clickせずダイアログを確認する',async()=>{
  const {driver,events} = setup('',[],{clickTimeout:true});
  await driver.prepare({provider:'gemini',browserId:'1',runId:'run',outputDir:__dirname});
  await driver.submit({prompt:'chair'});
  await driver.download(); await driver.download(); await driver.download();
  assert.equal(events.filter(e=>e==='open-image').length,1);
  assert.equal(events.filter(e=>e==='copy').length,1);
});
test('保存診断は固定subphaseと許可エラー情報だけを返す',async()=>{
  const error = Object.assign(new Error('secret body C:/private/file.png'),{code:'EACCES'});
  const {driver} = setup('',[],{clipboardError:error});
  await driver.prepare({provider:'gemini',browserId:'1',runId:'run',outputDir:__dirname});
  await driver.submit({prompt:'chair'});
  await driver.download();
  const failure = await driver.download();
  assert.equal(failure.failure.subphase,'clipboard_read');
  assert.equal(failure.failure.errorName,'Error');
  assert.equal(failure.failure.errorCode,'EACCES');
  assert.doesNotMatch(JSON.stringify(failure),/secret|private|\.png/);
});
test('検証PNGはファイル書込みを使わずMCP戻り値へ渡す',async()=>{
  const png=Buffer.alloc(24);Buffer.from('89504e470d0a1a0a','hex').copy(png);png.writeUInt32BE(1024,16);png.writeUInt32BE(559,20);
  const {driver,emitted}=setup('',[],{clipboardEntries:[{entries:[{mimeType:'image/png',base64:png.toString('base64')}]}]});
  await driver.prepare({provider:'gemini',browserId:'1',runId:'run',outputDir:__dirname});await driver.submit({prompt:'chair'});
  await driver.download();const result=await driver.download();
  assert.equal(result.state,'downloaded');assert.equal(result.base64,undefined);assert.equal(result.acquisition,'clipboard-image');
  assert.equal(emitted.length,1);assert.deepEqual(emitted[0].bytes,png);assert.equal(result.sha256,require('node:crypto').createHash('sha256').update(png).digest('hex'));
  assert.equal(result.path,undefined);assert.equal(result.outputs,undefined);
  assert.doesNotMatch(fs.readFileSync(__dirname+'/driver.js','utf8'),/fs\.writeFile|fs\.mkdir/);
});
test('16MiB上限を超えるPNGデータはBuffer変換前に拒否する',async()=>{
  const {driver}=setup('',[],{clipboardEntries:[{entries:[{mimeType:'image/png',base64:'A'.repeat(Math.ceil(16*1024*1024/3)*4+4)}]}]});
  await driver.prepare({provider:'gemini',browserId:'1',runId:'run',outputDir:__dirname});await driver.submit({prompt:'chair'});
  await driver.download();const result=await driver.download();
  assert.equal(result.code,'browser_image_too_large');assert.equal(result.failure.subphase,'png_size');
});

test('ChatGPT共有dialogと一意照合したアセットだけを取得し再取得は保存済みbyteを返す',async()=>{
  const folder=fs.mkdtempSync(require('node:path').join(require('node:os').tmpdir(),'studio-asset-test-'));
  try {
    const assetPath=require('node:path').join(folder,'asset.png');
    const png=Buffer.alloc(24);Buffer.from('89504e470d0a1a0a','hex').copy(png);png.writeUInt32BE(1024,16);png.writeUInt32BE(559,20);fs.writeFileSync(assetPath,png);
    const {driver,events,emitted}=setup('',[{width:1024,height:559,visible:true}],{assetPath,assets:[{id:'generated',kind:'image',url:'https://example.test/generated.png'},{id:'avatar',kind:'image',url:'https://example.test/avatar.png'}]});
    await driver.prepare({provider:'chatgpt',browserId:'2',runId:'run',outputDir:folder});await driver.submit({prompt:'chair'});
    assert.equal((await driver.download()).phase,'image-dialog');
    const receipt=await driver.download();assert.equal(receipt.state,'downloaded');assert.equal(receipt.acquisition,'generated-image');
    assert.deepEqual(emitted[0].bytes,png);assert.equal(receipt.path,undefined);assert.equal(receipt.base64,undefined);
    await driver.download();assert.deepEqual(events,['share-enter','bundle']);assert.equal(emitted.length,2);
  } finally {fs.rmSync(folder,{recursive:true,force:true});}
});

test('ChatGPTで異なるdialog画像や複数の一致assetは取得しない',async()=>{
  for(const mismatch of [true,false]) {
    const fixture={dialogSource:mismatch?'https://example.test/other.png':undefined,assets:[{id:'generated',kind:'image',url:'https://example.test/generated.png'},{id:'duplicate',kind:'image',url:'https://example.test/generated.png'}]};
    const {driver,events,emitted}=setup('',[{width:1024,height:559,visible:true}],fixture);
    await driver.prepare({provider:'chatgpt',browserId:'2',runId:'run',outputDir:__dirname});await driver.submit({prompt:'chair'});await driver.download();
    const receipt=await driver.download();assert.equal(receipt.phase,mismatch?'image-dialog':'image-asset');
    assert.deepEqual(events,['share-enter']);assert.equal(emitted.length,0);
  }
});
