import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { CreateSubtab, View } from "./studioNavigation";
import { getShortcutHelpSections, type ShortcutHelpSection } from "./studioKeyboardShortcuts";
import { IMAGE_COMMAND_REGISTRY } from "./imageCommandComposer.ts";
import "./MediaCreateWorkspace.css";

/** Sections in the Studio help surface. Keep these ids stable so `/help`
 * deep-links and assistive technology references survive copy changes. */
export type StudioHelpTopic =
  | "quick-start"
  | "create-generate"
  | "slash-commands"
  | "generation-presets"
  | "prompt-library"
  | "library-history"
  | "keyboard-shortcuts";

export interface StudioHelpTopicDefinition {
  id: StudioHelpTopic;
  label: string;
  description: string;
}

export const STUDIO_HELP_TOPICS: readonly StudioHelpTopicDefinition[] = Object.freeze([
  { id: "quick-start", label: "Quick Start", description: "アイデアから生成画像までの最短経路です。" },
  { id: "create-generate", label: "Create / Generate", description: "生成を実行する前に埋める項目です。" },
  { id: "slash-commands", label: "Slash Commands", description: "Prompt 起点の command palette と alias です。" },
  { id: "generation-presets", label: "Generation Presets", description: "再利用できる prompt、model、generation settings です。" },
  { id: "prompt-library", label: "Prompt Library", description: "再利用できる Character、Pose、Situation、Snippet のパーツです。" },
  { id: "library-history", label: "Library / History", description: "出力、asset、Queue の進捗、History がある場所です。" },
  { id: "keyboard-shortcuts", label: "Keyboard Shortcuts", description: "Registry に基づく navigation と generation のショートカットです。" },
]);

/** Stable alias for consumers that prefer an id-only projection. */
export const STUDIO_HELP_TOPIC_IDS: readonly StudioHelpTopic[] = Object.freeze(STUDIO_HELP_TOPICS.map((topic) => topic.id));
export const studioHelpTopics = STUDIO_HELP_TOPICS;
export const STUDIO_HELP_SECTIONS = STUDIO_HELP_TOPICS;
export const studioHelpSectionRegistry = STUDIO_HELP_TOPICS;
export type StudioHelpSectionId = StudioHelpTopic;

const STUDIO_HELP_FOCUSABLE_SELECTOR = [
  "button:not([disabled])",
  "a[href]",
  "input:not([disabled])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  '[tabindex]:not([tabindex="-1"])',
].join(",");

const TOPIC_ALIASES: Readonly<Record<string, StudioHelpTopic>> = Object.freeze({
  quick: "quick-start",
  start: "quick-start",
  create: "create-generate",
  generate: "create-generate",
  "create-generate": "create-generate",
  slash: "slash-commands",
  commands: "slash-commands",
  "slash-commands": "slash-commands",
  preset: "generation-presets",
  presets: "generation-presets",
  "generation-preset": "generation-presets",
  "generation-presets": "generation-presets",
  prompt: "prompt-library",
  snippets: "prompt-library",
  snippet: "prompt-library",
  "prompt-library": "prompt-library",
  library: "library-history",
  history: "library-history",
  "library-history": "library-history",
  keyboard: "keyboard-shortcuts",
  shortcuts: "keyboard-shortcuts",
  "keyboard-shortcuts": "keyboard-shortcuts",
  help: "slash-commands",
});

/** Normalize a callback/deep-link topic without exposing internal routing ids. */
export function normalizeStudioHelpTopic(value: unknown): StudioHelpTopic {
  const normalized = typeof value === "string"
    ? value.trim().toLocaleLowerCase().replace(/^\/+/, "").replace(/[/_]+/gu, "-").replace(/\s+/gu, "-").replace(/-+/gu, "-")
    : "";
  return TOPIC_ALIASES[normalized] ?? "quick-start";
}
export const resolveStudioHelpTopic = normalizeStudioHelpTopic;

export interface StudioHelpDialogProps {
  open: boolean;
  /** Current shell context used to project the same shortcut registry as App. */
  view?: View;
  createSubtab?: CreateSubtab;
  /** Controlled/deep-linked topic. Aliases such as `slash` and `shortcuts` are accepted. */
  topic?: StudioHelpTopic | string;
  /** One-shot initial topic for `/help` or a utility button. */
  initialTopic?: StudioHelpTopic | string;
  /** Compatibility spelling for callers that use an uncontrolled default. */
  defaultTopic?: StudioHelpTopic | string;
  onTopicChange?: (topic: StudioHelpTopic) => void;
  onClose: () => void;
}

interface HelpSectionProps {
  topic: StudioHelpTopicDefinition;
  active: boolean;
  children: ReactNode;
}

function HelpSection({ topic, active, children }: HelpSectionProps) {
  const headingId = `studio-help-heading-${topic.id}`;
  return (
    <section
      id={`studio-help-section-${topic.id}`}
      className={`shortcuts-help-section studio-help-section${active ? " active" : ""}`}
      role="tabpanel"
      aria-labelledby={headingId}
      data-help-topic={topic.id}
      data-active={active ? "true" : "false"}
    >
      <h3 id={headingId}>{topic.label}</h3>
      <p className="studio-help-section-description">{topic.description}</p>
      {children}
    </section>
  );
}

function ShortcutRows({ sections }: { sections: readonly ShortcutHelpSection[] }) {
  return (
    <div className="studio-help-shortcut-groups">
      {sections.map((section) => {
        const headingId = `studio-help-shortcut-${section.title.toLowerCase().replace(/\s+/gu, "-")}`;
        return (
          <section key={section.title} className="studio-help-shortcut-group" aria-labelledby={headingId}>
            <h4 id={headingId}>{section.title}</h4>
            <ul>
              {section.shortcuts.map((shortcut) => {
                const unavailable = shortcut.reserved || shortcut.enabled === false;
                return (
                  <li
                    key={`${section.title}-${shortcut.id}`}
                    className={unavailable ? "reserved" : undefined}
                    aria-disabled={unavailable ? "true" : undefined}
                    data-shortcut-id={shortcut.id}
                  >
                    <kbd>{shortcut.shortcut}</kbd>
                    <span className="shortcuts-help-label">
                      <strong>{shortcut.label}</strong>
                      {shortcut.description && <small>{shortcut.description}</small>}
                    </span>
                  </li>
                );
              })}
            </ul>
          </section>
        );
      })}
    </div>
  );
}

interface StudioHelpCommandRow {
  command: string;
  description: string;
  category: "prompt-parts" | "presets-settings" | "actions";
}

/** Keep command names/descriptions in lock-step with the composer registry. */
type RegistryCommandEntry = (typeof IMAGE_COMMAND_REGISTRY)[number] & {
  description?: string;
  category?: "prompt-parts" | "presets-settings" | "actions";
};
const registryCommandEntries = IMAGE_COMMAND_REGISTRY as readonly RegistryCommandEntry[];
const commandRows: readonly StudioHelpCommandRow[] = Object.freeze(
  registryCommandEntries.map((definition) => ({
    command: definition.aliases[0] ?? `/${definition.id}`,
    description: definition.description ?? definition.label,
    category: definition.category ?? (definition.id === "clear" || definition.id === "swap" || definition.id === "negative" || definition.id === "positive" || definition.id === "help" ? "actions" : definition.id === "preset" || definition.id === "model" || definition.id === "aspect" || definition.id === "size" || definition.id === "seed" || definition.id === "reference" ? "presets-settings" : "prompt-parts"),
  })),
);

function TopicBody({ topic, shortcutSections }: { topic: StudioHelpTopic; shortcutSections: readonly ShortcutHelpSection[] }) {
  switch (topic) {
    case "quick-start":
      return (
        <>
          <ol className="studio-help-list">
            <li><strong>Create → Image / Generate</strong> から始めます。</li>
            <li><strong>Image Model</strong> で Ready のモデルを選びます。</li>
            <li><strong>Positive Prompt</strong> に被写体・動作・光・雰囲気を普通の文章で書きます。</li>
            <li><strong>/</strong> を入力すると Character、Pose、Preset、Snippet などのコマンドを選べます。</li>
            <li><strong>Ctrl+Enter</strong>（または <strong>Meta+Enter</strong>）で現在の生成を送ります。</li>
            <li><strong>Queue</strong> で進捗を見て、結果は <strong>Library → Generated</strong> にあります。</li>
          </ol>
          <dl className="studio-help-definitions">
            <div><dt>Generation Preset</dt><dd>Prompt、model、image、generation settings をまとめた再利用設定です。</dd></div>
            <div><dt>Prompt Library</dt><dd>Character、Pose、Situation、Snippet などの再利用パーツです。</dd></div>
            <div><dt>Template</dt><dd>Storyboard など複数ステップの形であり、prompt part ではありません。</dd></div>
          </dl>
        </>
      );
    case "create-generate":
      return (
        <>
          <p>隠れた初期値ではなく、見える Create 面を使います。<strong>Image / Generate</strong> は1枚の画像、<strong>Storyboard</strong> は順番のあるシーン、<strong>Video / Generate</strong> と <strong>Video / Director</strong> が動画の入口です。</p>
          <ul className="studio-help-list">
            <li><strong>Image Model</strong> を選び、生成前にモデル状態を確認します。</li>
            <li><strong>Positive Prompt</strong> と <strong>Negative Prompt</strong> は直接編集します。Slash の選択は構造を保ったまま確認できます。</li>
            <li>必要なら <strong>Aspect ratio</strong>、<strong>Image size</strong>、<strong>Seed</strong>、ready な <strong>Reference image</strong> を設定します。</li>
            <li>見える <strong>Generate</strong> を押すか <strong>Ctrl+Enter</strong> を使います。ショートカットも同じ明示アクションです。</li>
          </ul>
        </>
      );
    case "slash-commands":
      return (
        <>
          <p>Slash Commands は、構造化された prompt parts と settings のためのキーボード操作です。prompt の境界で <strong>/</strong> を入力し、Arrow キー（または Home/End）で選び、Enter または Tab で確定します。Escape は palette を閉じて prompt を変えません。</p>
          <div className="studio-help-command-groups">
            {(["prompt-parts", "presets-settings", "actions"] as const).map((category) => (
              <div key={category}>
                <h4>{category === "prompt-parts" ? "Prompt parts" : category === "presets-settings" ? "Presets / settings" : "Actions"}</h4>
                <ul className="studio-help-list">
                  {commandRows.filter((row) => row.category === category).map((row) => <li key={row.command}><kbd>{row.command}</kbd><span>{row.description}</span></li>)}
                </ul>
              </div>
            ))}
          </div>
          <p className="form-hint"><strong>/char</strong>、<strong>/scene</strong>、日本語の role alias も使えます。URL/path のスラッシュや IME 変換中の入力は普通の文字のままです。</p>
        </>
      );
    case "generation-presets":
      return (
        <>
          <p><strong>Generation Presets</strong> は <strong>Library → Presets</strong> にあります。preset は版管理された再利用設定であり、単なる prompt 断片ではありません。</p>
          <ul className="studio-help-list">
            <li>Create の <strong>Save as preset</strong> で、現在の prompt、Image Model、image settings、generation settings、安全な references を保存します。</li>
            <li>preset の <strong>Use</strong> で Create に適用します。active preset stack は残るので、外したり並べ替えたりできます。</li>
            <li><strong>Import</strong> と <strong>Export</strong> は Studio の版付き形式です。取り込み前に preview と衝突を確認します。</li>
            <li>いまの自由記述 <strong>Positive Prompt</strong> は preset の寄与とは別です。送信時、server は Preset positive → 自由記述 Positive → Prompt Fragments → V2 role components の順で合成します。明示 settings は従来どおり preset / local override に従います。</li>
          </ul>
        </>
      );
    case "prompt-library":
      return (
        <>
          <p><strong>Prompt Library</strong> は再利用できる prompt components を保管します。まず簡単な editor から使い、必要なときだけ互換・revision の詳細を開きます。</p>
          <ul className="studio-help-list">
            <li><strong>Character</strong>、<strong>Pose</strong>、<strong>Outfit</strong>、<strong>Expression</strong>、<strong>Situation</strong>、<strong>Composition</strong>、<strong>Background</strong>、<strong>Camera</strong>、<strong>Lighting</strong>、<strong>Snippet</strong> などの type を選びます。</li>
            <li><strong>Snippet</strong> は role のない再利用断片です。<strong>/snippet</strong>（または <strong>/fragment</strong>）で選べ、展開文字列を textarea に焼き込みません。</li>
            <li>選択は component revision と namespace を provenance として残します。archived や範囲外の revision は候補になりません。</li>
            <li>版付き Prompt Library 形式の <strong>Import</strong>/<strong>Export</strong> では、壊れたファイルや衝突は変更前に preview されます。</li>
          </ul>
        </>
      );
    case "library-history":
      return (
        <>
          <p><strong>Library</strong> は生成結果と再利用 asset の共有場所です。<strong>Queue</strong> は進行中の仕事、<strong>History</strong> は Create を閉じたあとも残る Run の系譜です。</p>
          <ul className="studio-help-list">
            <li><strong>Generated</strong> は完成した出力カード、<strong>Assets</strong> は ready な references、<strong>Presets</strong> は Generation Presets と Prompt Library、<strong>Templates</strong> は再利用できる Storyboard の形です。</li>
            <li>出力を開くと viewed になります。見える <strong>Download</strong> を使い、保護メディアは認証済み asset 経路で取得します。</li>
            <li>再読み込みや面の切り替えで、server 所有の Run、Asset、OutputVersion、preset/component revision は置き換わりません。</li>
            <li>Queue と History は header / utility、またはキーボードショートカットから開けます。</li>
          </ul>
        </>
      );
    case "keyboard-shortcuts":
      return (
        <>
          <p>ここは Studio のキーボード resolver と同じ registry からの投影です。reserved / disabled の枠は見えるまま残り、番号は振り直しません。</p>
          <ShortcutRows sections={shortcutSections} />
        </>
      );
    default:
      return null;
  }
}

/**
 * Studio-wide help. The component is intentionally self-contained so the App
 * can wire it to a visible Help button and to `/help` without duplicating
 * content. Parent-owned navigation and focus restoration remain outside this
 * component.
 */
export function StudioHelpDialog({ open, view, createSubtab, topic, initialTopic, defaultTopic, onTopicChange, onClose }: StudioHelpDialogProps) {
  const dialogRef = useRef<HTMLElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const requestedTopic = topic ?? initialTopic ?? defaultTopic;
  const [activeTopic, setActiveTopic] = useState<StudioHelpTopic>(() => normalizeStudioHelpTopic(requestedTopic));
  const shortcutSections = useMemo(() => getShortcutHelpSections({ view, createSubtab }), [createSubtab, view]);

  useEffect(() => {
    if (!open) return;
    setActiveTopic(normalizeStudioHelpTopic(requestedTopic));
  }, [open, requestedTopic]);

  useEffect(() => {
    if (!open) return;
    // Focus only when the dialog opens. A controlled topic update after a tab
    // click must not steal focus back from the selected tab.
    closeButtonRef.current?.focus();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    // A `/help` deep-link should land on the requested section even though all
    // sections remain in the DOM for discoverability and screen-reader search.
    document.getElementById(`studio-help-section-${activeTopic}`)?.scrollIntoView?.({ block: "start" });
  }, [activeTopic, open]);

  const selectTopic = (next: StudioHelpTopic) => {
    setActiveTopic(next);
    onTopicChange?.(next);
    const section = document.getElementById(`studio-help-section-${next}`);
    section?.scrollIntoView?.({ block: "nearest" });
  };

  if (!open) return null;
  const dialogTitleId = "studio-help-title";
  return (
    <div
      className="shortcuts-help-backdrop studio-help-backdrop studio-help-drawer-backdrop"
      role="presentation"
      onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}
      onKeyDown={(event) => {
        if (event.key === "Escape" || event.code === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          onClose();
          return;
        }

        if (event.key !== "Tab" && event.code !== "Tab") return;

        const dialog = dialogRef.current;
        if (!dialog) return;
        const focusable = Array.from(
          dialog.querySelectorAll<HTMLElement>(STUDIO_HELP_FOCUSABLE_SELECTOR),
        );
        if (!focusable.length) return;

        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        const focused = document.activeElement;
        const focusedOutsideDialog = !focused || !dialog.contains(focused);

        if (event.shiftKey) {
          if (focused === first || focusedOutsideDialog) {
            event.preventDefault();
            last.focus();
          }
          return;
        }

        if (focused === last || focusedOutsideDialog) {
          event.preventDefault();
          first.focus();
        }
      }}
    >
      <section ref={dialogRef} className="shortcuts-help-dialog studio-help-dialog studio-help-drawer" role="dialog" aria-modal="true" aria-labelledby={dialogTitleId}>
        <header className="shortcuts-help-heading studio-help-heading">
          <div>
            <p className="eyebrow">STUDIO HELP</p>
            <h2 id={dialogTitleId}>Studio Help</h2>
            <p className="shortcuts-help-copy">Create、Prompt Library、Presets、キーボード操作の短い案内です。画面上の名前は English のままです。</p>
          </div>
          <button ref={closeButtonRef} type="button" className="icon-button" aria-label="Close Studio Help" onClick={onClose}>×</button>
        </header>
        <nav className="studio-help-topic-nav" aria-label="Studio Help sections">
          <div role="tablist" aria-label="Studio Help sections">
            {STUDIO_HELP_TOPICS.map((item) => (
              <button
                key={item.id}
                type="button"
                role="tab"
                id={`studio-help-tab-${item.id}`}
                aria-selected={activeTopic === item.id}
                aria-controls={`studio-help-section-${item.id}`}
                onClick={() => selectTopic(item.id)}
              >
                {item.label}
              </button>
            ))}
          </div>
        </nav>
        <div className="shortcuts-help-sections studio-help-sections">
          {STUDIO_HELP_TOPICS.map((item) => (
            <HelpSection key={item.id} topic={item} active={activeTopic === item.id}>
              <TopicBody topic={item.id} shortcutSections={shortcutSections} />
            </HelpSection>
          ))}
        </div>
        <footer className="shortcuts-help-footer"><button type="button" className="secondary-button" onClick={onClose}>Close</button></footer>
      </section>
    </div>
  );
}

export default StudioHelpDialog;
