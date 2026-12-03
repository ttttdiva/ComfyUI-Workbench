import { PassThrough } from "node:stream";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import { runCli } from "../src/cli";

const MODEL = "xai/grok-imagine-image-2.0-preview";

function runWithInput(value: string, generateImage?: never) {
  const input = new PassThrough();
  const output = new PassThrough();
  const chunks: Buffer[] = [];
  output.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
  const run = runCli({ input, output, generateImage });
  input.end(value);
  return run.then((exitCode) => ({ exitCode, text: Buffer.concat(chunks).toString("utf8") }));
}

describe("stdio transport", () => {
  it("writes one safe JSON error object for malformed JSON", async () => {
    const result = await runWithInput("not-json");
    expect(result.exitCode).toBe(1);
    expect(result.text.split("\n").filter(Boolean)).toHaveLength(1);
    expect(JSON.parse(result.text)).toEqual({ ok: false, error: { code: "invalid_request", message: "request is not valid JSON" } });
  });

  it("writes one success object without provider metadata", async () => {
    const generateImage = vi.fn(async () => ({ image: { base64: "aGVsbG8=", mediaType: "image/png" }, usage: {} })) as never;
    const input = new PassThrough();
    const output = new PassThrough();
    const chunks: Buffer[] = [];
    output.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    const run = runCli({ input, output, generateImage });
    input.end(JSON.stringify({ model: MODEL, prompt: "test" }));
    expect(await run).toBe(0);
    const lines = Buffer.concat(chunks).toString("utf8").split("\n").filter(Boolean);
    expect(lines).toHaveLength(1);
    expect(JSON.parse(lines[0])).toEqual({ ok: true, image: { base64: "aGVsbG8=", mime: "image/png" }, model: MODEL, usage: { imagesGenerated: 1 } });
  });

  it("accepts multiline prompts over stdin without changing the provider call", async () => {
    const generateImage = vi.fn(async () => ({ image: { base64: "aGVsbG8=", mediaType: "image/png" }, usage: {} })) as never;
    const input = new PassThrough();
    const output = new PassThrough();
    const chunks: Buffer[] = [];
    output.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    const prompt = "first line\nsecond line\r\nthird\tline";
    const run = runCli({ input, output, generateImage });
    input.end(JSON.stringify({ model: MODEL, prompt }));
    expect(await run).toBe(0);
    expect(generateImage.mock.calls[0]?.[0].prompt).toBe(prompt);
    expect(JSON.parse(Buffer.concat(chunks).toString("utf8"))).toMatchObject({ ok: true });
  });

  it("runs as a node process with a single machine-readable response", async () => {
    const cli = fileURLToPath(new URL("../dist/cli.js", import.meta.url));
    const secret = "do-not-print-this";
    const processResult = await new Promise<{ stdout: string; stderr: string; code: number | null }>((resolve, reject) => {
      const child = spawn(process.execPath, [cli], { env: { ...process.env, AI_GATEWAY_API_KEY: secret }, windowsHide: true });
      const stdout: Buffer[] = [];
      const stderr: Buffer[] = [];
      child.stdout.on("data", (chunk) => stdout.push(Buffer.from(chunk)));
      child.stderr.on("data", (chunk) => stderr.push(Buffer.from(chunk)));
      child.once("error", reject);
      child.once("close", (code) => resolve({ stdout: Buffer.concat(stdout).toString("utf8"), stderr: Buffer.concat(stderr).toString("utf8"), code }));
      child.stdin.end(JSON.stringify({ model: "https://example.invalid", prompt: "test" }));
    });
    expect(processResult.code).toBe(1);
    expect(processResult.stderr).toBe("");
    const stdout = processResult.stdout;
    expect(stdout.split("\n").filter(Boolean)).toHaveLength(1);
    expect(stdout).not.toContain(secret);
    expect(JSON.parse(stdout)).toEqual({ ok: false, error: { code: "invalid_request", message: "model must be an AI Gateway creator/model identifier" } });
  });
});
