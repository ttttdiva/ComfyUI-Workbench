import { describe, expect, it, vi } from "vitest";
import { generateImageRequest } from "../src/driver";
import { validateRequest } from "../src/protocol";

const MODEL = "xai/grok-imagine-image-2.0-preview";
const REF = { base64: "aGVsbG8=", mime: "image/png" };
const GENERATED = { base64: "aGVsbG8=", mediaType: "image/png" };

function successCall() {
  return vi.fn(async () => ({
    image: GENERATED,
    images: [GENERATED],
    usage: { inputTokens: 3, outputTokens: 4, totalTokens: 7 },
    // Deliberately provider-shaped fields: the driver must not return them.
    providerMetadata: { gateway: { apiKey: "do-not-return" } },
    responses: [{ modelId: "xai/provider-internal", headers: { authorization: "secret" } }],
  })) as never;
}

describe("Vercel image driver request boundary", () => {
  it.each([0, 1, 3])("builds the SDK prompt for %i references", async (count) => {
    const generateImage = successCall();
    const response = await generateImageRequest({
      model: MODEL,
      prompt: "a small test image",
      images: Array.from({ length: count }, () => REF),
      aspectRatio: "16:9",
      timeout: 10_000,
    }, { generateImage });

    expect(response.ok).toBe(true);
    expect(generateImage).toHaveBeenCalledTimes(1);
    const call = generateImage.mock.calls[0]?.[0];
    expect(call.model).toBe(MODEL);
    expect(call.n).toBe(1);
    expect(call.aspectRatio).toBe("16:9");
    expect(call.abortSignal).toBeInstanceOf(AbortSignal);
    if (count === 0) {
      expect(call.prompt).toBe("a small test image");
    } else {
      expect(call.prompt).toEqual({
        text: "a small test image",
        images: Array.from({ length: count }, () => new Uint8Array([104, 101, 108, 108, 111])),
      });
    }
  });

  it("preserves multiline natural-language prompts in the SDK call shape", async () => {
    const generateImage = successCall();
    const prompt = "line one\r\nline two\twith a tab\nline three";
    const response = await generateImageRequest({
      model: MODEL,
      prompt,
      images: [REF],
      aspectRatio: "1:1",
      timeout: 10_000,
    }, { generateImage });

    expect(response.ok).toBe(true);
    expect(generateImage.mock.calls[0]?.[0].prompt).toEqual({
      text: prompt,
      images: [new Uint8Array([104, 101, 108, 108, 111])],
    });
  });

  it("rejects more than three references before calling the provider", async () => {
    const generateImage = successCall();
    const response = await generateImageRequest({
      model: MODEL,
      prompt: "test",
      images: [REF, REF, REF, REF],
    }, { generateImage });
    expect(response).toEqual({ ok: false, error: { code: "invalid_request", message: "at most three image references are supported" } });
    expect(generateImage).not.toHaveBeenCalled();
  });

  it.each([
    { model: "https://evil.example/image", prompt: "test" },
    { model: "xai/model", prompt: "test", path: "C:\\secret\\image.png" },
    { model: "xai/model", prompt: "test", images: [{ base64: REF.base64, mime: REF.mime, url: "https://evil.example" }] },
  ])("rejects path/URL-like fields", async (input) => {
    const generateImage = successCall();
    const response = await generateImageRequest(input, { generateImage });
    expect(response.ok).toBe(false);
    expect(generateImage).not.toHaveBeenCalled();
  });

  it.each([
    { base64: "not-base64", mime: "image/png" },
    { base64: "aGVsbG8=", mime: "text/plain" },
    { base64: "aGVsbG8=", mime: "image/PNG" },
    { base64: "aGVsbG8=", mime: "image/png", extra: true },
  ])("rejects malformed image references", async (image) => {
    const generateImage = successCall();
    const response = await generateImageRequest({ model: MODEL, prompt: "test", images: [image] }, { generateImage });
    expect(response.ok).toBe(false);
    expect(generateImage).not.toHaveBeenCalled();
  });

  it.each([0, -1, Number.NaN, Number.POSITIVE_INFINITY, 600_001, "1000"])('rejects malformed timeout %p', async (timeout) => {
    const generateImage = successCall();
    const response = await generateImageRequest({ model: MODEL, prompt: "test", timeout }, { generateImage });
    expect(response.ok).toBe(false);
    expect(generateImage).not.toHaveBeenCalled();
  });

  it("returns only safe image/model/usage metadata and never provider metadata", async () => {
    const generateImage = successCall();
    const response = await generateImageRequest({ model: MODEL, prompt: "test" }, { generateImage });
    expect(response).toEqual({
      ok: true,
      image: { base64: GENERATED.base64, mime: GENERATED.mediaType },
      model: MODEL,
      usage: { imagesGenerated: 1, inputTokens: 3, outputTokens: 4, totalTokens: 7 },
    });
    expect(JSON.stringify(response)).not.toContain("do-not-return");
    expect(JSON.stringify(response)).not.toContain("authorization");
  });

  it("accepts the SDK's Uint8Array generated-file representation", async () => {
    const generateImage = vi.fn(async () => ({
      image: { uint8Array: new Uint8Array([104, 101, 108, 108, 111]), mediaType: "image/png" },
      usage: {},
    })) as never;
    const response = await generateImageRequest({ model: MODEL, prompt: "test" }, { generateImage });
    expect(response).toEqual({ ok: true, image: { base64: "aGVsbG8=", mime: "image/png" }, model: MODEL, usage: { imagesGenerated: 1 } });
  });

  it("does not expose provider error text or a gateway secret", async () => {
    const secret = "gateway-secret-test-value";
    const generateImage = vi.fn(async () => {
      throw new Error(`provider response included ${secret}`);
    }) as never;
    const response = await generateImageRequest({ model: MODEL, prompt: "test" }, { generateImage });
    expect(response).toEqual({ ok: false, error: { code: "generation_failed", message: "image generation failed" } });
    expect(JSON.stringify(response)).not.toContain(secret);
  });

  it("maps a provider timeout to a safe timeout error", async () => {
    const generateImage = vi.fn(async ({ abortSignal }: { abortSignal: AbortSignal }) => {
      await new Promise<never>((_, reject) => {
        abortSignal.addEventListener("abort", () => reject(new Error("aborted")), { once: true });
      });
      throw new Error("unreachable");
    }) as never;
    const response = await generateImageRequest({ model: MODEL, prompt: "test", timeout: 5 }, { generateImage });
    expect(response).toEqual({ ok: false, error: { code: "timeout", message: "image generation timed out" } });
  });

  it("does not accept a client-side default model", () => {
    expect(() => validateRequest({ prompt: "test" })).toThrowError(/model/);
  });
});
