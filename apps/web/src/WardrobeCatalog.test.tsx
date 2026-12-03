import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { WardrobeCatalog, extractWardrobeTags, wardrobeReferenceAssets } from "./WardrobeCatalog";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import type { LibraryAsset } from "./api/coreTypes";

const asset = (id: string, checksum: string, label: string): LibraryAsset => ({assetId:id, checksum, label, mediaType:"picture", mimeType:"image/png", state:"ready", contentUrl:`/api/v1/assets/${id}/content`});
const char = asset("ast_character", "a".repeat(64), "きりたん画像");
const outfit = asset("ast_outfit", "b".repeat(64), "コート画像");
const face = asset("ast_face", "c".repeat(64), "顔");
const reference = (a: LibraryAsset, role: "primary" | "face" | "outfit") => ({assetId:a.assetId,checksum:a.checksum,role});
async function fixture() {
  const variation = createFakeVariationProgramApiClient();
  const character = await variation.createComponent({componentKind:"selectable",roleId:"character",materialCategory:"character",namespacePath:"materials/kiritan",handle:"kiritan",label:"東北きりたん",templateSource:"single character",defaultCategory:"positive",referenceAssets:[reference(char,"primary"),reference(face,"face"),reference(outfit,"outfit")]});
  const coat = await variation.createComponent({componentKind:"selectable",roleId:"outfit",materialCategory:"outfit",namespacePath:"materials/coat",handle:"coat",label:"黄色いコート",templateSource:"yellow raincoat",defaultCategory:"positive",referenceAssets:[reference(outfit,"primary")]});
  return {variation,character,coat};
}
describe("着せ替えカタログ", () => {
  it("衣装のみ抽出し、髪・顔・背景・別キャラクターを混入しない", () => {
    const tags = ["yellow_raincoat","white_shirt","blue_hair","hair_ribbon","green_eyes","background","holding_coat"].map(tag => ({tag,group:"general",confidence:.9}));
    expect(extractWardrobeTags([...tags,{tag:"character",group:"character",confidence:1}])).toBe("yellow raincoat, white shirt");
  });
  it("キャラクター参照に衣装素材の画像を含めず、各一覧の選択・D&Dを分離", async () => {
    const {character,coat}=await fixture(); const onSelect=vi.fn(); const onRegister=vi.fn(async()=>{}); const onClear=vi.fn();
    expect(wardrobeReferenceAssets(character).map(x=>x.assetId)).toEqual([char.assetId,face.assetId]);
    render(<WardrobeCatalog components={[character,coat]} selectedCharacter={character.componentId} onSelect={onSelect} onRegister={onRegister} onClear={onClear} onEdit={()=>{}} />);
    fireEvent.click(screen.getByRole("button",{name:"衣装: 黄色いコート"}));
    expect(onSelect).toHaveBeenCalledWith(coat,"outfit");
    fireEvent.click(screen.getByRole("button",{name:"選択解除"}));
    expect(onClear).toHaveBeenCalledWith("character");
    const file=new File(["x"],"dress.png",{type:"image/png"});
    fireEvent.change(screen.getByLabelText("衣装画像を追加"),{target:{files:[file]}});
    await waitFor(()=>expect(onRegister).toHaveBeenCalledWith(file,"outfit"));
    expect(await screen.findByText("1 件の素材を登録しました。")).toBeInTheDocument();
    const another=new File(["y"],"portrait.png",{type:"image/png"});
    fireEvent.drop(screen.getByLabelText("キャラクター画像を追加").closest(".wardrobe-section")!,{dataTransfer:{files:[another]}});
    await waitFor(()=>expect(onRegister).toHaveBeenCalledWith(another,"character"));
  });
  it("通常生成Composerでキャラ参照と衣装スロットを独立して選び、衣装を参照画像に追加しない",async()=>{
    const {variation,character,coat}=await fixture();
    const api=createFakeImageGenerationApiClient();
    const catalog=await api.getImageGenerationCatalog!();
    const base=catalog.selections.find(item=>item.imageModelSelectionId==="ims_fake_anima")!;
    const controls=[{id:"moss_ref_fidelity",label:"Fidelity",type:"number" as const,defaultValue:.65}];
    api.getImageGenerationCatalog=vi.fn(async()=>({...catalog,controls,selections:[{...base,controls,defaults:{moss_ref_fidelity:.65},maxInputAssets:4,maxReferenceAssets:4,supportedAttachmentRoles:["reference"]}]}));
    const inspect=vi.fn(async()=>({sourceType:"asset" as const,sourceId:char.assetId,assetId:char.assetId,checksum:char.checksum,parentAvailable:false,metadata:{width:1024,height:1024,format:"PNG"}}));
    render(<ImageGenerationComposer apiClient={api} variationProgramApiClient={variation} imageToolsApiClient={{inspect} as unknown as import("./api/imageToolsClient").ImageToolsApiClient} assets={[face,outfit]} prompt="full body" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst/>);
    fireEvent.click(await screen.findByRole("tab",{name:/^(プロンプトツール|Prompt Tools)$/}));
    const panel=await screen.findByRole("region",{name:"着せ替えカタログ"});
    fireEvent.click(await within(panel).findByRole("button",{name:"キャラクター: 東北きりたん"}));
    fireEvent.click(within(panel).getByRole("button",{name:"衣装: 黄色いコート"}));
    await waitFor(()=>expect(document.querySelector('.prompt-workbench-slot.is-selected[data-role="character"]')).toHaveAttribute("data-component-id",character.componentId));
    expect(document.querySelector('.prompt-workbench-slot.is-selected[data-role="outfit"]')).toHaveAttribute("data-component-id",coat.componentId);
    expect(inspect).toHaveBeenCalledWith({sourceType:"asset",sourceId:char.assetId});
    expect(screen.getByRole("button",{name:"Clear selected reference 東北きりたん",hidden:true})).toBeInTheDocument();
    expect(screen.queryByRole("button",{name:"Clear selected reference コート画像",hidden:true})).not.toBeInTheDocument();
  });
});
