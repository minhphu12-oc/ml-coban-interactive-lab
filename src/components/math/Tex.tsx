import katex from "katex";

const macros = {
  // \tok{key}{content}  → interactive token (see InteractiveFormula)
  "\\tok": "\\htmlData{tok=#1}{#2}",
};

export function renderTex(tex: string, displayMode = false): string {
  return katex.renderToString(tex, {
    displayMode,
    throwOnError: false,
    strict: "ignore",
    trust: (ctx) => ctx.command === "\\htmlData",
    macros: { ...macros },
  });
}

/** Static KaTeX formula. Works in both server and client components. */
export function Tex({
  children,
  display = false,
  className = "",
}: {
  children: string;
  display?: boolean;
  className?: string;
}) {
  return (
    <span
      className={`${display ? "formula-display block overflow-x-auto py-1" : ""} ${className}`}
      dangerouslySetInnerHTML={{ __html: renderTex(children, display) }}
    />
  );
}
