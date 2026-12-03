import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { CreateDock } from "./CreateDock";
import { LocaleProvider, useLocale } from "./i18n";
import { MediaStage } from "./MediaStage";
const key = "generation-studio:create-layout:v1";
afterEach(() => localStorage.removeItem(key));
it("壊れた保存値を読み込んでも配置を復旧し、操作を保存できる", () => {
  localStorage.setItem(key, "not-json");
  const { container } = render(<CreateDock media="image" hasResult={false}><div className="media-create-host">draft</div></CreateDock>);
  fireEvent.click(screen.getByRole("button", { name: "配置" }));
  fireEvent.change(screen.getByRole("slider", { name: "履歴欄の幅" }), { target: { value: "360" } });
  fireEvent.click(screen.getByRole("checkbox", { name: "履歴を左に配置" }));
  expect(container.querySelector(".create-dock")).toHaveAttribute("data-history-left", "true");
  expect(JSON.parse(localStorage.getItem(key)!)).toMatchObject({ historyWidth: 360, historyLeft: true });
  fireEvent.click(screen.getByRole("button", { name: "配置をリセット" }));
  expect(container.querySelector(".create-dock")).toHaveAttribute("data-history-left", "false");
});
it("保存された幅が範囲外でもStageのための幅を確保する", () => {
  localStorage.setItem(key, JSON.stringify({ createWidth: 9000, historyWidth: -20 }));
  render(<CreateDock media="image" hasResult={false}>draft</CreateDock>);
  fireEvent.click(screen.getByRole("button", { name: "配置" }));
  expect(screen.getByRole("slider", { name: "作成欄の幅" })).toHaveValue("480");
  expect(screen.getByRole("slider", { name: "履歴欄の幅" })).toHaveValue("160");
});

function LanguageSwitch() { const { setLocale } = useLocale(); return <button onClick={() => setLocale("en")}>English</button>; }
it("画像の空状態と配置設定を日本語と英語で切り替える", () => {
  render(<LocaleProvider><LanguageSwitch /><CreateDock media="image" hasResult={false}><MediaStage media="image" /></CreateDock></LocaleProvider>);
  expect(screen.getByText("画像はまだありません")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "配置" }));
  expect(screen.getByRole("slider", { name: "履歴欄の幅" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "English" }));
  expect(screen.getByText("No image yet")).toBeInTheDocument();
  expect(screen.getByRole("slider", { name: "History width" })).toBeInTheDocument();
});
