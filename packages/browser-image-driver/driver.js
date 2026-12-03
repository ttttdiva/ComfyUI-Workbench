/* CUA js セッションへ読み込む固定ドライバー。入力は引数のデータとして渡す。 */
var studioBrowserImage = (() => {
  let tab, job, prepared = false, submitted = false, downloadStarted = false, copyRequested = false, output, outputBytes, downloadDimensions;
  const role = (type, name) => tab.playwright.getByRole(type, { name, exact: true });
  const result = async (state, extra = {}) => ({ state, tabId: tab?.id,
    conversationUrl: tab ? await tab.url() : undefined, ...extra });
  const snapshot = () => tab.playwright.domSnapshot();
  let sendAttempted = false, intendedPrompt;
  let generatedSource;
  const problem = async text => {
    if(job?.provider==='chatgpt') {
      const overlay=role('dialog','リクエストが多すぎます');
      if(await overlay.count()===1 && await overlay.isVisible()) {
        const heading=overlay.getByRole('heading',{name:'リクエストが多すぎます',exact:true});
        const ok=overlay.getByRole('button',{name:'了解',exact:true});
        if(await heading.count()===1 && await ok.count()===1) {
          await ok.press('Enter'); await snapshot();
          return result('running',{phase:'dismiss-overlay',continueImmediately:true,submissionAttempted:sendAttempted});
        }
      }
    }
    if (/CAPTCHA|本人確認を完了|Verify you are human/.test(text)) return result('failed', {code:'browser_human_verification_required'});
    return null;
  };
  const fail = code => result('failed', {code});
  let downloadSubphase = 'idle', lastDownloadFailure;
  let prepareSubphase = 'idle', lastPrepareFailure;
  const failureCategory = error => {
    const message = String(error?.message || '');
    if (/\bEPERM\b|\bEACCES\b|permission denied|operation not permitted/i.test(message)) return 'filesystem_permission';
    if (/is not a function|not supported|unsupported|not available|not defined/i.test(message)) return 'unsupported_api';
    if (/strict.mode|resolved to \d+ elements|multiple elements/i.test(message)) return 'strict_mode';
    if (/intercept|obscured|not receiving pointer/i.test(message)) return 'intercepted';
    if (/no.matches|no element|not found/i.test(message)) return 'no_matches';
    if (/deadline|timed out|timeout/i.test(message)) return 'timeout';
    return 'unclassified';
  };
  const waitVisible = async control => {
    for(let attempt=0;attempt<3;attempt++) {
      try { await control.waitFor({state:'visible',timeoutMs:3000}); return; }
      catch(error) {
        if(attempt===2 || !['timeout','no_matches'].includes(failureCategory(error)))throw error;
        await snapshot();
      }
    }
  };
  const downloadFailure = (code, error) => {
    const errorName = ['Error','TypeError','RangeError','ReferenceError','SyntaxError','DOMException'].includes(error?.name)
      ? error.name : 'UnknownError';
    const errorCode = ['EACCES','EPERM','ENOENT','EEXIST','ENOSPC','EROFS','ERR_ACCESS_DENIED','ERR_MODULE_NOT_FOUND','ERR_INVALID_ARG_TYPE','ERR_INVALID_ARG_VALUE'].includes(error?.code)
      ? error.code : 'unclassified';
    lastDownloadFailure = {subphase:downloadSubphase,errorName,errorCode,category:failureCategory(error)};
    return {state:'failed',code,failure:lastDownloadFailure};
  };
  let transientReads = 0, pendingAcquisition = 0;
  const pending = async phase => ++pendingAcquisition > 120
    ? fail('browser_image_acquisition_timeout') : result('running',{phase});
  const controlVisible = async control => {
    try { return await control.count() === 1 && await control.isVisible(); }
    catch (error) {
      if (/deadline|timed out|timeout|no.matches/i.test(String(error)) && ++transientReads <= 12) return false;
      throw error;
    }
  };
  const imageReady = async image => {
    try {
      if (!image || await image.count() !== 1 || !await image.isVisible()) return null;
      const info = await image.evaluate(el => ({complete:el.complete,
        width:el.naturalWidth,height:el.naturalHeight,
        visible:el.getBoundingClientRect().width > 0 && el.getBoundingClientRect().height > 0}));
      transientReads = 0;
      return info.complete && info.visible && info.width >= 256 && info.height >= 256 ? info : null;
    } catch (error) {
      if (/deadline|timed out|timeout|no.matches/i.test(String(error)) && ++transientReads <= 12) return null;
      throw error;
    }
  };
  // ChatGPT の画像カードは assistant role block の外にも配置される。
  // 公開 DOM 証拠: github.com/YosefHayim/ai-browser-bridge/issues/2
  const chatImage = async () => {
    const candidates = tab.playwright.getByRole('main').getByRole('img', {name:/^(Generated image|Image generated|生成された画像|生成画像|画像が生成されました)/i});
    const matched = [];
    for (const item of await candidates.all()) {
      const info = await item.evaluate(el => ({
        user:!!el.closest('[data-message-author-role="user"]'),
        complete:el.complete,width:el.naturalWidth,height:el.naturalHeight,
        visible:el.getBoundingClientRect().width > 0 && el.getBoundingClientRect().height > 0
      }));
      if (!info.user && info.complete && info.visible && info.width >= 256 && info.height >= 256) matched.push(item);
    }
    return matched.length === 1 ? matched[0] : null;
  };
  return {
    async prepare(args) {
      try {
      prepareSubphase = 'validate_job'; lastPrepareFailure = undefined;
      if (tab && job?.runId!==args.runId) return fail('browser_job_already_open');
      if (tab && prepared) return result('ready');
      if (!['gemini', 'chatgpt'].includes(args.provider) || !args.runId || !args.outputDir)
        return fail('browser_invalid_job');
      const path = await import('node:path');
      if (!path.isAbsolute(args.outputDir) || !(args.sourcePaths || []).every(p => path.isAbsolute(p)))
        return fail('browser_invalid_path');
      if(!tab) {
      job = {...args, sourcePaths: [...(args.sourcePaths || [])]};
      prepared = false; submitted = false; downloadStarted = false; copyRequested = false; output = undefined; downloadDimensions = undefined;
      outputBytes = undefined;
      generatedSource = undefined;
      sendAttempted=false; intendedPrompt=undefined;
      transientReads = 0; pendingAcquisition = 0;
      downloadSubphase = 'idle'; lastDownloadFailure = undefined;
      prepareSubphase = 'open_tab';
      tab = await cua.createBrowserTab(args.browserId,
        args.provider === 'gemini' ? 'https://gemini.google.com/app' : 'https://chatgpt.com/',
        {sessionName:'🖼️ Generation Studio'});
      prepareSubphase = 'initial_state';
      await tab.markHandoff();
      }
      const text = await snapshot();
      const error = await problem(text); if (error) return error;
      if (args.provider === 'gemini') {
        prepareSubphase = 'composer_ready';
        await waitVisible(role('textbox','Gemini へのプロンプトを入力'));
        prepareSubphase = 'image_mode_check';
        if (!await role('button','画像の選択を解除').count()) {
        prepareSubphase = 'tools_open';
        await role('button','アップロードとツール').click();
        await snapshot();
        prepareSubphase = 'image_mode_visible';
        const imageMode = role('menuitemcheckbox','画像を作成');
        await waitVisible(imageMode);
        prepareSubphase = 'image_mode_select';
        try { await imageMode.click(); }
        catch(error) {
          if (!['timeout','no_matches','intercepted'].includes(failureCategory(error))) throw error;
          // モード切替済みかを再観測し、選択済みなら再clickしない。
          await snapshot();
          if (!await role('button','画像の選択を解除').count()) {
            if (!await controlVisible(imageMode)) throw error;
            await imageMode.click();
          }
        }
        await snapshot();
        }
        prepareSubphase = 'image_mode_ready';
        await waitVisible(role('button','画像の選択を解除'));
      } else {
        if (!await role('textbox','ChatGPT とチャットする').count()) return fail('browser_composer_unavailable');
      }
      if (job.sourcePaths.length) {
        prepareSubphase = 'upload_menu';
        await role('button',job.provider === 'gemini' ? 'アップロードとツール' : 'ファイルなどを追加').click();
        await snapshot();
        if (job.provider === 'chatgpt') {
          await tab.playwright.getByText('写真やファイルを追加',{exact:true}).click();
          await snapshot();
        }
        const pending = tab.playwright.waitForEvent('filechooser',{timeoutMs:10000});
        prepareSubphase = 'file_chooser';
        await tab.playwright.getByText(job.provider === 'gemini' ? 'ファイルをアップロード' : 'コンピューターからアップロード',{exact:true}).click();
        try {
          const chooser = await pending;
          prepareSubphase = 'file_upload';
          if (job.sourcePaths.length > 1 && !chooser.isMultiple()) return fail('browser_multiple_upload_unavailable');
          await chooser.setFiles(job.sourcePaths);
        } catch {
          return fail('browser_file_upload_not_allowed');
        }
        await snapshot();
        if (job.provider === 'gemini') {
          prepareSubphase = 'attachment_visible';
          await role('img','attachment').nth(job.sourcePaths.length - 1).waitFor({state:'visible',timeoutMs:20000});
          await snapshot();
        }
      }
      prepared = true;
      prepareSubphase = 'ready';
      return result('ready');
      } catch(error) {
        lastPrepareFailure={subphase:prepareSubphase,
          category:failureCategory(error),
          errorName:['Error','TypeError','RangeError','ReferenceError'].includes(error?.name)?error.name:'UnknownError',
          errorCode:['EPERM','EACCES','ERR_ACCESS_DENIED'].includes(error?.code)?error.code:'unclassified'};
        return {state:'failed',code:'browser_prepare_failed',failure:lastPrepareFailure};
      }
    },
    async submit({prompt}) {
      if(job?.provider==='chatgpt' && sendAttempted) {
        const overlay=await problem(await snapshot());if(overlay)return overlay;
        const messages=await tab.playwright.getByRole('main').locator('[data-message-author-role="user"]').allTextContents({timeoutMs:3000});
        if(messages.some(message=>message.trim()===intendedPrompt.trim())) {
          submitted=true;return result('submitted',{submissionAttempted:true});
        }
        return result('running',{phase:'submit-observation',submissionAttempted:true});
      }
      if (!tab || submitted) return fail('browser_duplicate_submit_prevented');
      if (!prepared) return fail('browser_not_prepared');
      const text = await snapshot();
      const error = await problem(text); if (error) return error;
      if (typeof prompt !== 'string' || !prompt.trim()) return fail('browser_empty_prompt');
      const composer = role('textbox',job.provider === 'gemini' ? 'Gemini へのプロンプトを入力' : 'ChatGPT とチャットする');
      await composer.fill(prompt);
      await snapshot();
      if(job.provider==='chatgpt') {
        const overlay=await problem(await snapshot());if(overlay)return overlay;
        intendedPrompt=prompt; sendAttempted=true;
        try { await role('button','プロンプトを送信する').press('Enter'); }
        catch(error) {if(!['timeout','no_matches','intercepted'].includes(failureCategory(error)))throw error;}
        await snapshot();
        return result('running',{phase:'submit-observation',submissionAttempted:true});
      }
      // 送信後の通信エラーでも再送しない。poll で専用タブの状態を確認する。
      submitted = true;
      await role('button',job.provider === 'gemini' ? 'プロンプトを送信' : 'プロンプトを送信する').click();
      await snapshot();
      return result('submitted');
    },
    async poll() {
      if(job?.provider==='chatgpt' && sendAttempted && !submitted) {
        const observed=await this.submit({prompt:intendedPrompt});
        if(observed.state!=='submitted')return observed;
      }
      if (!tab || !submitted) return fail('browser_not_submitted');
      const text = await snapshot();
      const error = await problem(text); if (error) return error;
      if (job.provider === 'gemini') {
        if (await role('button','回答を停止').count()) return result('running');
        const images = role('img',/（AI 生成）$/);
        if (await imageReady(images) && await role('button','画像をコピー').count() === 1)
          return result('complete');
      }
      if (job.provider === 'chatgpt') {
        if (/button "(生成を停止|応答を停止|回答を停止|Stop generating|Stop streaming)"/.test(text)) return result('running');
        if (await chatImage()) return result('complete');
        if (/画像.{0,20}(生成できません|作成できません)|unable to (generate|create).*image/i.test(text))
          return fail('browser_generation_refused');
      }
      return result('running');
    },
    async download() {
      try {
      const overlay=await problem(await snapshot());if(overlay)return overlay;
      downloadSubphase = 'image_readiness';
      if (output) {
        await nodeRepl.emitImage({bytes:outputBytes,mimeType:'image/png'});
        return result('downloaded',output);
      }
      if(job.provider==='chatgpt') {
        if(!downloadStarted) {
          const state=await this.poll();if(state.state!=='complete')return state;
          const generatedImage=await chatImage();const ready=await imageReady(generatedImage);
          if(!ready)return pending('image-loading');
          generatedSource=await generatedImage.evaluate(el=>el.currentSrc||el.src);
          downloadDimensions={width:ready.width,height:ready.height};
          // 実観測済みの画像共有dialogを開く。リンクコピーや外部共有は行わない。
          const share=tab.playwright.getByRole('main').getByRole('button',{name:/^(この画像を共有する|Share this image)$/});
          if(!await controlVisible(share))return pending('image-dialog');
          downloadSubphase='image_share_open';
          downloadStarted=true;
          try { await share.press('Enter'); }
          catch(error) {if(!['timeout','no_matches','intercepted'].includes(failureCategory(error)))throw error;}
          await snapshot();
          return result('running',{phase:'image-dialog'});
        }
        const dialog=tab.playwright.getByRole('dialog');
        if(!await controlVisible(dialog))return pending('image-dialog');
        const matchingImages=[];
        for(const candidate of await dialog.getByRole('img').all()) {
          if(await candidate.evaluate(el=>el.currentSrc||el.src)===generatedSource)matchingImages.push(candidate);
        }
        if(matchingImages.length!==1)return pending('image-dialog');
        const dialogImage=matchingImages[0];
        const ready=await imageReady(dialogImage);
        if(!ready)return pending('image-loading');
        const source=await dialogImage.evaluate(el=>el.currentSrc||el.src);
        if(source!==generatedSource || ready.width!==downloadDimensions.width || ready.height!==downloadDimensions.height)
          return downloadFailure('browser_image_dimensions_mismatch');
        downloadSubphase='page_asset_observe';
        const capability=await tab.capabilities.get('pageAssets');
        await capability.documentation();
        const inventory=await capability.list();
        const matching=inventory.assets.filter(asset=>asset.kind==='image'&&asset.url===source);
        if(matching.length!==1)return pending('image-asset');
        downloadSubphase='page_asset_bundle';
        const bundle=await capability.bundle({inventoryId:inventory.id,assetIds:[matching[0].id]});
        if(bundle.assets.length!==1 || bundle.failures.length)return downloadFailure('browser_generated_asset_unavailable');
        // 公開pageAssetsが返した生成画像artifactだけを読む。書込み/一般パス探索はしない。
        downloadSubphase='page_asset_read';
        const fs=await import('node:fs/promises');
        if((await fs.stat(bundle.assets[0].path)).size>16*1024*1024)return downloadFailure('browser_image_too_large');
        const bytes=await fs.readFile(bundle.assets[0].path);
        downloadSubphase='png_signature';
        if(bytes.length<24||bytes.subarray(0,8).toString('hex')!=='89504e470d0a1a0a')return downloadFailure('browser_invalid_image');
        downloadSubphase='png_dimensions';
        if(bytes.readUInt32BE(16)!==ready.width||bytes.readUInt32BE(20)!==ready.height)return downloadFailure('browser_image_dimensions_mismatch');
        const {createHash}=await import('node:crypto');
        output={mimeType:'image/png',acquisition:'generated-image',width:ready.width,height:ready.height,
          sha256:createHash('sha256').update(bytes).digest('hex'),byteLength:bytes.length};
        outputBytes=bytes;downloadSubphase='image_emit';
        await nodeRepl.emitImage({bytes,mimeType:'image/png'});return result('downloaded',output);
      }
      if (!downloadStarted) {
        const state = await this.poll();
        if (state.state !== 'complete') return state;
        const generatedImage = job.provider === 'gemini' ? role('img',/（AI 生成）$/) : await chatImage();
        const ready = await imageReady(generatedImage);
        if (!ready) return pending('image-loading');
        downloadDimensions = {width:ready.width,height:ready.height};
        // クリップボードの古い画像を成果へ混ぜない。サイトの画像コピーだけを取得する。
        downloadSubphase = 'clipboard_sentinel';
        await tab.clipboard.writeText(`studio-image-copy:${job.runId}:${Date.now()}`);
        // click が timeout しても送達済みの可能性があるため、画像を二重clickしない。
        downloadStarted = true;
        downloadSubphase = 'image_click';
        try { await generatedImage.click(); }
        catch (error) { if (!/deadline|timed out|timeout/i.test(String(error))) throw error; }
        await snapshot();
        return result('running',{phase:'image-dialog'});
      }
      if (!copyRequested) {
        downloadSubphase = 'copy_control';
        if (job.provider === 'gemini') {
          // CUA 公開 locator API に hover はない。実観測済みライトボックスを開き、
          // hover に依存しない可視の操作バーからコピーする。
          const lightbox = role('dialog','画像を拡大表示するライトボックス');
          if (!await controlVisible(lightbox)) return pending('image-dialog');
          const copy = lightbox.getByRole('button',{name:'画像をコピー',exact:true});
          if (!await controlVisible(copy)) return pending('image-dialog');
          copyRequested = true;
          downloadSubphase = 'copy_click';
          try { await copy.click(); }
          catch (error) { if (!/deadline|timed out|timeout/i.test(String(error))) throw error; }
        } else {
          // 公式 Images FAQ の画像選択→Copy の UI 契約。テキスト回答の Copy は使わない。
          const dialog = tab.playwright.getByRole('dialog');
          if (!await controlVisible(dialog)) return pending('image-dialog');
          const copy = dialog.getByRole('button',{name:/^(画像をコピー|Copy image|コピー|Copy)$/});
          if (!await controlVisible(copy)) return pending('image-dialog');
          copyRequested = true;
          downloadSubphase = 'copy_click';
          try { await copy.click(); }
          catch (error) { if (!/deadline|timed out|timeout/i.test(String(error))) throw error; }
        }
        copyRequested = true;
        downloadSubphase = 'copy_postcondition';
        await snapshot();
      }
      downloadSubphase = 'clipboard_read';
      const items = await tab.clipboard.read();
      downloadSubphase = 'clipboard_image_select';
      const images = items.flatMap(i => i.entries).filter(e => e.mimeType === 'image/png' && e.base64);
      if (images.length === 0) return pending('image-copy');
      if (images.length !== 1) return downloadFailure('browser_image_copy_unavailable');
      downloadSubphase = 'png_size';
      if (images[0].base64.length > Math.ceil(16 * 1024 * 1024 / 3) * 4)
        return downloadFailure('browser_image_too_large');
      downloadSubphase = 'buffer_import';
      const {Buffer: NodeBuffer} = await import('node:buffer');
      downloadSubphase = 'buffer_decode';
      const bytes = NodeBuffer.from(images[0].base64,'base64');
      if (bytes.length > 16 * 1024 * 1024) return downloadFailure('browser_image_too_large');
      downloadSubphase = 'png_signature';
      if (bytes.length < 24 || bytes.subarray(0,8).toString('hex') !== '89504e470d0a1a0a')
        return downloadFailure('browser_invalid_image');
      downloadSubphase = 'png_dimensions';
      if (bytes.readUInt32BE(16) !== downloadDimensions.width || bytes.readUInt32BE(20) !== downloadDimensions.height)
        return downloadFailure('browser_image_dimensions_mismatch');
      downloadSubphase = 'output_result';
      const {createHash} = await import('node:crypto');
      output = {sha256:createHash('sha256').update(bytes).digest('hex'),byteLength:bytes.length,
        mimeType:'image/png',acquisition:'clipboard-image',...downloadDimensions};
      outputBytes = bytes;
      downloadSubphase = 'image_emit';
      await nodeRepl.emitImage({bytes:outputBytes,mimeType:'image/png'});
      return result('downloaded',output);
      } catch (error) {
        return downloadFailure('browser_download_failed',error);
      }
    },
    async cancel() {
      if (!tab) return result('cancelled');
      await snapshot();
      if (job.provider === 'gemini' && await role('button','回答を停止').count()) {
        await role('button','回答を停止').click(); await snapshot();
      }
      if (job.provider === 'chatgpt') {
        const stop = tab.playwright.getByRole('button',{name:/^(生成を停止|応答を停止|回答を停止|Stop generating|Stop streaming)$/});
        if (await stop.count() === 1) { await stop.click(); await snapshot(); }
      }
      return result('cancelled');
    },
    async cleanup() {
      if (tab) await tab.close();
      tab = undefined; job = undefined;
      outputBytes = undefined;
      return {state:'closed'};
    },
    async diagnose() {
      if (!tab || !job) return {state:'failed',code:'browser_not_prepared'};
      const imageLocator = role('img',/（AI 生成）$/);
      const api = {
        locatorEvaluate:typeof imageLocator.evaluate === 'function',
        pageEvaluate:typeof tab.playwright.evaluate === 'function',
        clipboardRead:typeof tab.clipboard?.read === 'function',
        clipboardWriteText:typeof tab.clipboard?.writeText === 'function',
        screenshot:typeof tab.screenshot === 'function'
      };
      // 診断画像は MCP の image content として返す。全文 DOM/履歴は保存しない。
      await nodeRepl.emitImage(await tab.screenshot({fullPage:false}));
      return result('diagnostic',{api,prepareSubphase,prepareFailure:lastPrepareFailure,downloadSubphase,failure:lastDownloadFailure});
    }
  };
})();
