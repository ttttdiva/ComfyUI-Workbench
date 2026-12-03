/**
 * Render-only guard for server-owned Canvas text.
 *
 * Opaque IDs are necessary in the transport and mutation payloads, but they
 * are not useful in the production Canvas surface.  Keep this helper at the
 * display boundary so provider summaries, instructions, and labels cannot
 * accidentally turn into a second lineage/debug surface.  Callers must still
 * pass the original values to action callbacks; this function never mutates
 * transport data.
 */

const serverOpaquePrefixes = [
  "aev", "anr", "aps", "arl", "arv", "art", "ast", "att", "atu", "bat", "brp", "bst", "bti", "bun", "cap", "cag", "cbe", "cik", "cimp", "cip", "cmd", "cmp", "cvl",
  "crec", "crv", "cts", "cva", "cvb", "cve", "cve2", "cvg", "cvn", "cvr", "cvs", "eva", "evt", "gal", "gen", "gmd",
  "h3a", "h3c", "h3d", "h3g", "h3j", "h3p", "h3r", "h3v", "hpr", "hrec", "idp", "idv", "idem", "imp", "ien", "ifm", "igcap", "imd", "ims",
  "isa", "isp", "lmd", "llp", "lpm", "lease", "man", "obx", "ofv", "op", "out", "outv", "pat", "pdr", "pgg", "pgj", "pgr", "pip", "pkp", "pkr", "pmt",
  "ppl", "prj", "prm", "prn", "prv", "psr", "pst", "pts", "ptv", "prun", "rbr", "rec", "ref", "req", "rev", "rpf", "rrc", "rtf",
  "run", "sam", "sch", "seq", "ses", "sgr", "siv", "fsv", "sqi", "sqt", "sta", "str", "skd", "skv", "tmp", "txt", "upl", "vapp", "vbind", "vcan", "vcap", "vcom", "vimp",
  "vid", "vjob", "vout", "vpc", "vpcr", "vpf", "vpg", "vpgr", "vpl", "vpre", "vps", "vpsr", "vpv", "vreq", "vrev", "vws",
  "wad", "wfc", "wfd", "wfp", "wfv", "wsl", "wsp", "wrk", "job", "model", "provider", "canvas", "plan", "proposal", "session",
  "turn", "prompt", "revision", "source", "src",
] as const;

const serverOpaquePrefixPattern = [...new Set(serverOpaquePrefixes)].sort((left, right) => right.length - left.length).join("|");
const serverOpaqueTokenPattern = new RegExp(
  `(?:\\b(?:${serverOpaquePrefixPattern})_[A-Za-z0-9][A-Za-z0-9_-]{7,160}\\b|` +
  // Future server namespaces generally include a numeric/digest component.
  // Requiring one here avoids redacting ordinary prose such as
  // ``warm_lighting`` while still covering an unlisted namespace.
  `\\b[a-z][a-z0-9_]{1,31}_(?=[A-Za-z0-9_-]{8,160}\\b)(?=[A-Za-z0-9_-]*\\d)[A-Za-z0-9_-]{8,160}\\b|` +
  `\\b[0-9a-f]{64}\\b)`,
  "gi",
);
const sensitiveDisplayTextPattern = /(?:Bearer\s+[A-Za-z0-9._~-]{16,}|sk-[A-Za-z0-9_-]{16,}|(?:api[_-]?key|access[_-]?token|secret|password|credential)\s*[:=]|(?:[A-Za-z]:[\\/]|\\\\|(?:^|[\s(])\/(?:[A-Za-z0-9_.-]+[\\/])|(?:^|[\s(])\.\.[\\/]))/i;

const hiddenCanvasFieldPattern = /(?:^(?:id|ids|checksum|checksums|source|sources|ref|refs)$|(?:^|_)[a-z][a-z0-9]*_ids?(?:$|_)|(?:^|_)(?:revision(?:_id)?|artifact(?:_id)?|workspace(?:_id)?|project(?:_id)?|parent_revision_id|reference(?:_id)?|source(?:_id)?|binding(?:_id)?|run(?:_id)?|model(?:_id)?|provider(?:_id)?|session(?:_id)?|turn(?:_id)?|proposal(?:_id)?|job(?:_id)?|canvas(?:_id)?|plan(?:_id)?|checksum|checksums|ids?|refs?)(?:$|_)|(?:^|_)(?:raw|graph|path|filepath|filename|token|secret|password|credential|authorization|api[_-]?key)(?:$|_))/i;

export function scrubCanvasDisplayText(value: unknown): string {
  const text = value === undefined || value === null ? "" : String(value);
  if (sensitiveDisplayTextPattern.test(text)) return "[sensitive content omitted]";
  return text.replace(serverOpaqueTokenPattern, "[internal reference omitted]");
}

/** Return whether a semantic diff field is transport/lineage-only. */
export function isHiddenCanvasField(value: string): boolean {
  // Plans from older API clients used camelCase while newer wire DTOs use
  // snake_case.  Normalize both spellings before applying the same
  // transport/lineage denylist (e.g. modelId -> model_id).
  const normalized = value.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`);
  return hiddenCanvasFieldPattern.test(value) || hiddenCanvasFieldPattern.test(normalized);
}
