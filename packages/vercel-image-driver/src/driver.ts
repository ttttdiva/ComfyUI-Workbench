import { generateImage as sdkGenerateImage, type GenerateImageResult } from "ai";
import {
  DEFAULT_TIMEOUT_MS,
  DriverProtocolError,
  type DriverResponse,
  type ImageGenerationRequest,
  safeErrorResponse,
  sanitizeUsage,
  validateOutputImage,
  validateRequest,
} from "./protocol.js";

export type GenerateImageCall = (options: {
  model: string;
  prompt: string | { text: string; images: Uint8Array[] };
  n: 1;
  aspectRatio?: `${number}:${number}`;
  abortSignal: AbortSignal;
}) => Promise<GenerateImageResult>;

export interface DriverDependencies {
  generateImage?: GenerateImageCall;
}

/**
 * Execute one validated request through the Vercel AI SDK global provider.
 * The caller supplies only a model string; the SDK resolves it through the
 * AI Gateway and reads AI_GATEWAY_API_KEY from process environment itself.
 */
export async function generateImageRequest(
  request: unknown,
  dependencies: DriverDependencies = {},
): Promise<DriverResponse> {
  let validated;
  try {
    validated = validateRequest(request);
  } catch (error) {
    return safeErrorResponse(error);
  }

  const controller = new AbortController();
  const timeoutMs = validated.timeout || DEFAULT_TIMEOUT_MS;
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  // A long-lived default timer must not hold a one-shot worker process open.
  if (typeof timer === "object" && "unref" in timer && typeof timer.unref === "function") timer.unref();

  const prompt = validated.images.length > 0
    ? { text: validated.prompt, images: validated.images.map((image) => image.bytes) }
    : validated.prompt;
  const call = dependencies.generateImage ?? (sdkGenerateImage as unknown as GenerateImageCall);

  try {
    const result = await call({
      model: validated.model,
      prompt,
      n: 1,
      aspectRatio: validated.aspectRatio,
      abortSignal: controller.signal,
    });
    const image = validateOutputImage(result.image ?? result.images?.[0]);
    return {
      ok: true,
      image,
      // The requested model was validated as a safe creator/model identifier;
      // provider response metadata is intentionally not returned.
      model: validated.model,
      usage: sanitizeUsage(result.usage),
    };
  } catch (error) {
    if (controller.signal.aborted) {
      return safeErrorResponse(new DriverProtocolError("timeout", "image generation timed out"));
    }
    return safeErrorResponse(error);
  } finally {
    clearTimeout(timer);
  }
}
