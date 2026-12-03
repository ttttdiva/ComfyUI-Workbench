import userEvent from "@testing-library/user-event";
import { fireEvent, render, screen, within, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { MediaCreateWorkspace } from "./MediaCreateWorkspace";
import { ImageWorkspaceSlot } from "./ImageWorkspaceLayout";
import { ImageAspectChoices, framePresets } from "./ImageAspectChoices";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";

it("desktopは左2（制作補助・入力）、右設定、下部操作へ同じcontrolを1つだけ配置する", () => {
 render(<MediaCreateWorkspace media="image"><input aria-label="Prompt draft" defaultValue="kept" /><ImageWorkspaceSlot name="tools"><button>Existing preset</button></ImageWorkspaceSlot><ImageWorkspaceSlot name="settings"><input aria-label="Existing CFG" defaultValue="7" /></ImageWorkspaceSlot><ImageWorkspaceSlot name="bottom"><button>Existing generate</button></ImageWorkspaceSlot></MediaCreateWorkspace>);
 // プロンプトツール・プリセットは左端の制作補助asideへ配置し、入力欄内には残さない。
 expect(screen.getByRole("complementary", {name:"制作補助"})).toBeInTheDocument();
 expect(within(screen.getByRole("complementary", {name:"制作補助"})).getByText("Existing preset")).toBeInTheDocument();
 expect(screen.getByText("Existing preset").closest(".media-create-host")).toBeNull();
 expect(screen.getAllByText("Existing preset")).toHaveLength(1);
 expect(within(screen.getByRole("complementary", {name:"生成設定"})).getByRole("textbox",{name:"Existing CFG"})).toHaveValue("7");
 expect(within(screen.getByRole("region", {name:"サイズ・Seedと生成"})).getByText("Existing generate")).toBeInTheDocument();
 expect(screen.getAllByRole("textbox",{name:"Prompt draft"})).toHaveLength(1);
 expect(screen.queryByText("入力 → 生成 → 仕上げ")).not.toBeInTheDocument();
});

it("動画とmobileには画像専用のpaneを追加しない", () => {
 const view=render(<MediaCreateWorkspace media="video"><ImageWorkspaceSlot name="tools"><button>Existing preset</button></ImageWorkspaceSlot><ImageWorkspaceSlot name="settings"><button>Video setting</button></ImageWorkspaceSlot></MediaCreateWorkspace>);
 expect(screen.queryByRole("complementary",{name:"生成設定"})).not.toBeInTheDocument();
 expect(screen.queryByRole("complementary",{name:"制作補助"})).not.toBeInTheDocument();
 expect(screen.getByText("Video setting")).toBeInTheDocument();expect(screen.getAllByText("Existing preset")).toHaveLength(1);view.unmount();
 const original=window.matchMedia;
 window.matchMedia=vi.fn().mockReturnValue({matches:true,addEventListener:vi.fn(),removeEventListener:vi.fn()});
 try {render(<MediaCreateWorkspace media="image"><ImageWorkspaceSlot name="tools"><button>Mobile preset</button></ImageWorkspaceSlot><ImageWorkspaceSlot name="settings"><button>Mobile setting</button></ImageWorkspaceSlot></MediaCreateWorkspace>);expect(screen.queryByRole("complementary",{name:"生成設定"})).not.toBeInTheDocument();expect(screen.queryByRole("complementary",{name:"制作補助"})).not.toBeInTheDocument();expect(screen.getByText("Mobile setting")).toBeInTheDocument();expect(screen.getAllByText("Mobile preset")).toHaveLength(1);}finally{window.matchMedia=original;}
});

it("fixed dimensions and invalid proposals cannot be selected",async()=>{
 const change=vi.fn();const view=render(<ImageAspectChoices width={{min:1024,max:1024,step:32}} height={{min:1024,max:1024,step:32}} currentWidth={1024} currentHeight={1024} onChange={change}/>);
 expect(screen.getAllByRole("radio").every(input=>input.hasAttribute("disabled"))).toBe(true);
 view.rerender(<ImageAspectChoices width={{min:1024,max:1024,step:32}} height={{min:1024,max:2048,step:32}} currentWidth={1024} currentHeight={1024} isValid={(w,h)=>w*h<=1024*1024} onChange={change}/>);
 const radios=screen.getAllByRole("radio"); expect(radios[0]).toBeDisabled();expect(radios[2]).toBeDisabled();await userEvent.click(radios[0]);expect(change).not.toHaveBeenCalled();
});

describe("アスペクト比の単一選択",()=>{
 it("寸法の刻み・上下限を守る",()=>{for(const p of framePresets({min:64,max:2048,step:32},{min:64,max:2048,step:32},1024,1024)){expect(p.width%32).toBe(0);expect(p.height%32).toBe(0);expect(p.width).toBeLessThanOrEqual(2048);expect(p.height).toBeGreaterThanOrEqual(64);}});
 it("radioで一件だけ選び、無効時には変更しない",()=>{const change=vi.fn();const view=render(<ImageAspectChoices width={{step:32}} height={{step:32}} currentWidth={1024} currentHeight={1024} onChange={change}/>);expect(screen.getAllByRole("radio")).toHaveLength(3);expect(screen.getByRole("radio",{name:"正方形"})).toBeChecked();fireEvent.click(screen.getByRole("radio",{name:"横"}));expect(change).toHaveBeenCalledOnce();view.rerender(<ImageAspectChoices width={{step:32}} height={{step:32}} currentWidth={1024} currentHeight={1024} onChange={change} disabled/>);expect(screen.getByRole("radio",{name:"横"})).toBeDisabled();});
});

it("実Composerの幅・高さ・seedは下部一か所、他の設定は右に常時存在する",async()=>{
 const client=createFakeImageGenerationApiClient();const original=await client.getImageGenerationCatalog!();
 client.getImageGenerationCatalog=async()=>({...original,defaults:{image_model_selection_id:"ims_layout"},selections:[{imageModelSelectionId:"ims_layout",label:"Layout fixture",available:true,issues:[],transport:"local",executorKind:"comfy",defaults:{width:1024,height:1024,seed:73,steps:20},controls:[{id:"width",label:"Width",type:"number",defaultValue:1024,min:64,max:2048,step:32},{id:"height",label:"Height",type:"number",defaultValue:1024,min:64,max:2048,step:32},{id:"seed",label:"Seed",type:"number",defaultValue:73},{id:"steps",label:"Steps",type:"range",defaultValue:20,min:1,max:50,step:1},{id:"cfg",label:"CFG",type:"number",defaultValue:7,min:1,max:20,step:1}],maxInputAssets:0}]});
 render(<MediaCreateWorkspace media="image"><ImageGenerationComposer apiClient={client} assets={[]} prompt="A room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst/></MediaCreateWorkspace>);
 await waitFor(()=>expect(screen.getAllByRole("spinbutton",{name:"Width",hidden:true})).toHaveLength(1));
 const bottom=screen.getByRole("region",{name:"サイズ・Seedと生成"});
 expect(within(bottom).getByRole("spinbutton",{name:"Width",hidden:true})).toHaveValue(1024);
 expect(within(bottom).getByRole("spinbutton",{name:"Seed",hidden:true})).toHaveValue(73);
 expect(within(screen.getByRole("complementary",{name:"生成設定"})).getByRole("spinbutton",{name:"Steps",hidden:true})).toHaveValue(20);
 fireEvent.click(screen.getByRole("radio",{name:"横"}));
 const slider=screen.getByRole("slider",{name:"Steps slider",hidden:true}); fireEvent.change(slider,{target:{value:"25"}}); expect(screen.getByRole("spinbutton",{name:"Steps",hidden:true})).toHaveValue(25); fireEvent.change(screen.getByRole("spinbutton",{name:"Steps",hidden:true}),{target:{value:"30"}}); expect(slider).toHaveValue("30");
 const cfgSlider=screen.getByRole("slider",{name:"CFG slider",hidden:true}); fireEvent.change(cfgSlider,{target:{value:"9"}}); expect(screen.getByRole("spinbutton",{name:"CFG",hidden:true})).toHaveValue(9); fireEvent.change(screen.getByRole("spinbutton",{name:"CFG",hidden:true}),{target:{value:"11"}}); expect(cfgSlider).toHaveValue("11"); expect(cfgSlider.style.getPropertyValue("--image-slider-progress")).toBe(`${(11-1)/(20-1)*100}%`);
 expect(screen.queryByRole("slider",{name:"Width slider",hidden:true})).not.toBeInTheDocument();
 expect(Number((screen.getByRole("spinbutton",{name:"Width",hidden:true}) as HTMLInputElement).value)).toBeGreaterThan(Number((screen.getByRole("spinbutton",{name:"Height",hidden:true}) as HTMLInputElement).value));
});

it("右設定のLoRAは複数選択と独立した有効状態・強度を維持する", async () => {
 const user=userEvent.setup(); const client=createFakeImageGenerationApiClient();const original=await client.getImageGenerationCatalog!();
 client.getImageGenerationCatalog=async()=>({...original,defaults:{image_model_selection_id:"ims_lora_layout"},selections:[{imageModelSelectionId:"ims_lora_layout",label:"LoRA fixture",group:"ComfyUI Local / SDXL",executorKind:"comfy",available:true,issues:[],controls:[],defaults:{},maxLoras:4,loraOptions:[{adapterId:"wad_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",label:"styles/blue.safetensors",defaultStrength:1},{adapterId:"wad_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",label:"styles/grain.safetensors",defaultStrength:.7}]}]});
 render(<MediaCreateWorkspace media="image"><ImageGenerationComposer apiClient={client} assets={[]} prompt="A room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst/></MediaCreateWorkspace>);
 await user.click(await screen.findByRole("button",{name:"Add LoRA"}));
 await user.click(screen.getByRole("button",{name:"Add styles/blue.safetensors"}));
 await user.click(screen.getByRole("button",{name:"Add styles/grain.safetensors"}));
 await user.click(screen.getByRole("button",{name:"Close"}));
 const pane=within(screen.getByRole("complementary",{name:"生成設定"}));
 const enabled=pane.getAllByRole("checkbox",{name:/Enable LoRA/});expect(enabled).toHaveLength(2);
 expect(enabled[0]).toBeChecked();expect(enabled[1]).toBeChecked();await user.click(enabled[0]);expect(enabled[0]).not.toBeChecked();expect(enabled[1]).toBeChecked();
 const strengths=pane.getAllByRole("spinbutton",{name:/LoRA .* strength/});expect(strengths).toHaveLength(2);expect(strengths[1]).toHaveValue(.7);
 expect(pane.queryByRole("radio",{name:/LoRA/})).not.toBeInTheDocument();
});

 it("上限がstepに整列しないcatalogでも比率候補はstepを守る", () => {
 const bounds={min:64,max:1000,step:64};
 for(const frame of framePresets(bounds,bounds,2048,2048)){ expect(frame.width).toBeLessThanOrEqual(1000); expect(frame.height).toBeLessThanOrEqual(1000); expect((frame.width-64)%64).toBe(0); expect((frame.height-64)%64).toBe(0); }
});

it("下段のシードはクリアで空（毎回ランダム）にし、乱数ボタンで有効な整数を入れる", async () => {
 const client=createFakeImageGenerationApiClient();const original=await client.getImageGenerationCatalog!();
 client.getImageGenerationCatalog=async()=>({...original,defaults:{image_model_selection_id:"ims_seed_layout"},selections:[{imageModelSelectionId:"ims_seed_layout",label:"Seed fixture",available:true,issues:[],transport:"local",executorKind:"comfy",defaults:{width:1024,height:1024,seed:73},controls:[{id:"width",label:"Width",type:"number",min:64,max:2048,step:32,defaultValue:1024},{id:"height",label:"Height",type:"number",min:64,max:2048,step:32,defaultValue:1024},{id:"seed",label:"Seed",type:"number",min:0,max:2147483647,step:1,defaultValue:73}]} as never]});
 render(<MediaCreateWorkspace media="image"><ImageGenerationComposer apiClient={client} assets={[]} prompt="A room" setPrompt={vi.fn()} onJobCreated={vi.fn()} onOpenLibrary={vi.fn()} mediaFirst/></MediaCreateWorkspace>);
 const bottom=await screen.findByRole("region",{name:"サイズ・Seedと生成"});
 await waitFor(()=>expect(within(bottom).getByRole("spinbutton",{name:"Seed",hidden:true})).toHaveValue(73));
 fireEvent.click(within(bottom).getByRole("button",{name:"シードをクリア（毎回ランダム）",hidden:true}));
 expect(within(bottom).getByRole("spinbutton",{name:"Seed",hidden:true})).toHaveValue(null);
 expect(within(bottom).queryByRole("button",{name:"シードをクリア（毎回ランダム）",hidden:true})).not.toBeInTheDocument();
 fireEvent.click(within(bottom).getByRole("button",{name:"ランダムなシードを入れる",hidden:true}));
 const seed=Number((within(bottom).getByRole("spinbutton",{name:"Seed",hidden:true}) as HTMLInputElement).value);
 expect(Number.isInteger(seed)).toBe(true); expect(seed).toBeGreaterThanOrEqual(0); expect(seed).toBeLessThan(2147483647);
 expect(within(bottom).getByText("W")).toBeInTheDocument(); expect(within(bottom).getByRole("spinbutton",{name:"Width",hidden:true})).toHaveValue(1024);
});
