import { readPrompt } from "../helpers/getPrompt";

/**
 * Localized Whisper.cpp initial prompts.
 *
 * Whisper treats these strings as decoder context, not as instructions. Keep
 * every preset in the selected transcription language so English context does
 * not bias multilingual dictation toward English.
 */
const PREDEFINED_WHISPER_PROMPTS: Record<string, string> = {
  en: readPrompt("whisper").trim(),
  es: "Transcripción de texto técnico con puntuación y uso de mayúsculas correctos, incluidos nombres de aplicaciones, frameworks y jerga: Vue.js, React, Svelte, TextEdit, Cursor, Zed, Spotify, JSDoc, Whisper for Mac. También puedes decir: abrir [aplicación], cerrar [nombre de la aplicación], buscar [consulta]. Mantén una transcripción natural. No transcribas sonidos de relleno como [tos], [suspiro] o [eh].",
  fr: "Transcription de texte technique avec une ponctuation et des majuscules correctes, y compris les noms d’applications, de frameworks et le jargon : Vue.js, React, Svelte, TextEdit, Cursor, Zed, Spotify, JSDoc, Whisper for Mac. Vous pouvez aussi dire : ouvrir [application], quitter [nom de l’application], rechercher [requête]. Gardez une transcription naturelle. Ne transcrivez pas les sons de remplissage comme [toux], [soupir] ou [euh].",
  de: "Transkription technischer Texte mit korrekter Zeichensetzung und Großschreibung, einschließlich App-Namen, Framework-Namen und Fachbegriffen: Vue.js, React, Svelte, TextEdit, Cursor, Zed, Spotify, JSDoc, Whisper for Mac. Du kannst auch sagen: [App] öffnen, [App-Name] beenden, [Suchanfrage] suchen. Die Transkription soll natürlich klingen. Fülllaute wie [Husten], [Seufzen] oder [äh] nicht transkribieren.",
  it: "Trascrizione di testo tecnico con punteggiatura e maiuscole corrette, inclusi nomi di app, framework e termini tecnici: Vue.js, React, Svelte, TextEdit, Cursor, Zed, Spotify, JSDoc, Whisper for Mac. Puoi anche dire: apri [app], chiudi [nome app], cerca [query]. Mantieni la trascrizione naturale. Non trascrivere suoni riempitivi come [tosse], [sospiro] o [ehm].",
  pt: "Transcrição de texto técnico com pontuação e uso de maiúsculas corretos, incluindo nomes de aplicativos, frameworks e termos técnicos: Vue.js, React, Svelte, TextEdit, Cursor, Zed, Spotify, JSDoc, Whisper for Mac. Você também pode dizer: abrir [aplicativo], fechar [nome do aplicativo], pesquisar [consulta]. Mantenha a transcrição natural. Não transcreva sons de preenchimento como [tosse], [suspiro] ou [ahn].",
  ru: "Точная расшифровка технического текста с правильной пунктуацией и заглавными буквами, включая названия приложений, фреймворков и термины: Vue.js, React, Svelte, TextEdit, Cursor, Zed, Spotify, JSDoc, Whisper for Mac. Можно также сказать: открыть [приложение], закрыть [название приложения], найти [запрос]. Сохраняйте естественную речь. Не записывайте звуки-паразиты, например [кашель], [вздох] или [э-э].",
  ja: "アプリ名、フレームワーク名、専門用語を含む技術的な文章を、適切な句読点と表記で文字起こしします。Vue.js、React、Svelte、TextEdit、Cursor、Zed、Spotify、JSDoc、Whisper for Mac。次のような指示もできます：[アプリ]を開く、[アプリ名]を終了する、[検索語]を検索する。自然な文章にしてください。[咳]、[ため息]、[えーと]などのつなぎ音は文字起こししません。",
  ko: "앱 이름, 프레임워크 이름, 전문 용어를 포함한 기술 문장을 올바른 문장 부호와 대소문자로 받아씁니다: Vue.js, React, Svelte, TextEdit, Cursor, Zed, Spotify, JSDoc, Whisper for Mac. 다음과 같이 말할 수도 있습니다: [앱] 열기, [앱 이름] 종료, [검색어] 검색. 자연스럽게 받아쓰고 [기침], [한숨], [음] 같은 군더더기 소리는 받아쓰지 않습니다.",
  zh: "准确转写技术内容，并正确使用标点和大小写，包括应用名称、框架名称和术语：Vue.js、React、Svelte、TextEdit、Cursor、Zed、Spotify、JSDoc、Whisper for Mac。也可以说：打开[应用]、退出[应用名称]、搜索[查询]。保持转写自然，不要转写[咳嗽]、[叹气]或[嗯]等填充语气声。",
};

/** Auto-detect and unsupported languages intentionally receive no preset. */
export function getPredefinedWhisperPrompt(language: string): string {
  return PREDEFINED_WHISPER_PROMPTS[language] || "";
}

export const WHISPER_PROMPT_MODES = ["none", "predefined", "custom"] as const;
export type WhisperPromptMode = (typeof WHISPER_PROMPT_MODES)[number];

export function resolveWhisperPrompt(options: {
  promptMode?: string;
  prompt?: string;
  language?: string;
}): string {
  switch (options.promptMode) {
    case "predefined":
      return getPredefinedWhisperPrompt(options.language || "auto");
    case "custom":
      return options.prompt?.trim() || "";
    case "none":
    default:
      return "";
  }
}
