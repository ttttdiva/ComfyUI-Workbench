import { useId } from "react";

type Dimension = { min?: number; max?: number; step?: number; defaultValue?: unknown; enabled?: boolean };
export function framePresets(width: Dimension, height: Dimension, currentWidth: number, currentHeight: number) {
  const area = Math.max(1, currentWidth * currentHeight);
  const align = (value: number, control: Dimension) => {
    const step = control.step || 1;
    const min = control.min ?? step;
    const max = control.max ?? 8192;
    const alignedMax = min + Math.floor((max - min) / step) * step;
    return Math.max(min, Math.min(alignedMax, Math.floor((value - min) / step) * step + min));
  };
  return [{ id: "portrait", label: "縦", ratio: 3 / 4 }, { id: "square", label: "正方形", ratio: 1 }, { id: "landscape", label: "横", ratio: 4 / 3 }].map(item => ({ ...item, width: align(Math.sqrt(area * item.ratio), width), height: align(Math.sqrt(area / item.ratio), height) }));
}

/** 単一選択だけをradioにする。LoRAや独立booleanの選択には使わない。 */
export function ImageAspectChoices({ width, height, currentWidth, currentHeight, disabled, isValid, onChange }: { width: Dimension; height: Dimension; currentWidth: number; currentHeight: number; disabled?: boolean; isValid?: (width: number, height: number) => boolean; onChange: (width: number, height: number) => void }) {
  const name = useId();
  const selected = currentWidth === currentHeight ? "square" : currentWidth > currentHeight ? "landscape" : "portrait";
  return <fieldset className="image-aspect-choices"><legend>アスペクト比</legend><div>{framePresets(width, height, currentWidth, currentHeight).map(item => <label key={item.id} title={`${item.width} × ${item.height}`}><input type="radio" name={name} value={item.id} checked={selected === item.id} disabled={disabled || width.enabled === false || height.enabled === false || (width.min === width.max && width.min !== undefined && item.width !== currentWidth) || (height.min === height.max && height.min !== undefined && item.height !== currentHeight) || (width.min === width.max && width.min !== undefined && height.min === height.max && height.min !== undefined) || (item.id === "portrait" ? item.width >= item.height : item.id === "landscape" ? item.width <= item.height : item.width !== item.height) || (isValid && !isValid(item.width, item.height))} onChange={() => onChange(item.width, item.height)} /><span className={`image-aspect-icon image-aspect-icon-${item.id}`} aria-hidden="true" /><span>{item.label}</span></label>)}</div></fieldset>;
}
