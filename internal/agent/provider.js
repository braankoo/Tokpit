// Written by Tokpit. Tells Pi about the local model Tokpit started and makes it ask
// before changing anything, for this run only; Pi's own settings are not
// changed.
import { homedir } from "node:os";
import { isAbsolute, relative, resolve } from "node:path";

const readOnly = new Set(["read", "grep", "find", "ls"]);

// outside reports whether a tool's path leaves the working folder.
function outside(cwd, path) {
  if (typeof path !== "string" || path === "") return false;
  let p = path.replace(/^@/, "");
  if (p === "~" || p.startsWith("~/")) p = homedir() + p.slice(1);
  const r = relative(cwd, resolve(cwd, p));
  return r === ".." || r.startsWith("../") || isAbsolute(r);
}

function askFirst(pi) {
  const always = new Set();
  pi.on("tool_call", async (event, ctx) => {
    const tool = event.toolName;
    const out = outside(ctx.cwd, event.input?.path);
    if (readOnly.has(tool) && !out) return;
    const declined = { block: true, reason: "The user declined this. Ask what to do instead." };
    if (!ctx.hasUI) return declined;

    if (ctx.mode === "rpc") {
      // Tokpit draws the question and remembers "always".
      const ok = await ctx.ui.confirm("tokpit-approve", JSON.stringify({ tool, input: event.input, outside: out }));
      return ok ? undefined : declined;
    }
    if (always.has(tool) && !out) return;
    const what = event.input?.command ?? event.input?.path ?? JSON.stringify(event.input);
    const options = ["Yes", "No"];
    if (!out) options.push(`Always allow ${tool} in this session`);
    const answer = await ctx.ui.select(`Allow ${tool}${out ? " outside the folder" : ""}?\n${what}`, options);
    if (answer === options[2] && answer) always.add(tool);
    return answer && answer !== "No" ? undefined : declined;
  });
}

export default function (pi) {
  askFirst(pi);
  const e = process.env;
  const ctx = Number(e.TOKPIT_AGENT_CTX);
  pi.registerProvider("tokpit", {
    baseUrl: e.TOKPIT_AGENT_URL,
    apiKey: "local",
    api: "openai-completions",
    models: [
      {
        id: e.TOKPIT_AGENT_MODEL,
        name: e.TOKPIT_AGENT_NAME,
        reasoning: false,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: ctx,
        maxTokens: Math.min(8192, Math.floor(ctx / 4)),
        compat: {
          supportsStore: false,
          supportsDeveloperRole: false,
          supportsReasoningEffort: false,
          maxTokensField: "max_tokens",
        },
      },
    ],
  });
}
