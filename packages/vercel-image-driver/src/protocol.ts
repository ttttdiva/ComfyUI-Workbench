import { Buffer } from "node:buffer";

/** The transport intentionally has a very small, JSON-only surface. */
export interface ImageReferenceInput {
  /** Canonical RFC 4648 base64 without a data URL prefix. */
  base64: string;
  /** Lower-case image MIME type. */
  mime: string;
}

export interface ImageGenerationRequest {
  /** AI Gateway creator/model identifier supplied by worker configuration. */
  model: string;
  /** Human-authored prompt; references are carried separately in `images`. */
  prompt: string;
  /** At most three in-memory image references. */
  images?: ImageReferenceInput[];
  /** AI SDK aspect ratio, for example `16:9`. */
  aspectRatio?: string;
  /** Generation timeout in milliseconds. */
  timeout?: number;
}

export interface ValidatedImageGenerationRequest {
  model: string;
  prompt: string;
  images: Array<{ bytes: Uint8Array; mime: string }>;
  aspectRatio?: `${number}:${number}`;
  timeout: number;
}

export interface ImageGenerationSuccess {
  ok: true;
  image: {
    base64: string;
    mime: string;
  };
  model: string;
  usage: SafeUsage;
}

export interface ImageGenerationFailure {
  ok: false;
  error: {
    code: SafeErrorCode;
    message: string;
  };
}

export type DriverResponse = ImageGenerationSuccess | ImageGenerationFailure;

export type SafeErrorCode =
  | "invalid_request"
  | "input_too_large"
  | "timeout"
  | "generation_failed";

export interface SafeUsage {
  imagesGenerated: number;
  inputTokens?: number;
  outputTokens?: number;
  totalTokens?: number;
}

export const MAX_REFERENCE_COUNT = 3;
export const MAX_REFERENCE_BYTES = 8 * 1024 * 1024;
export const MAX_REFERENCE_TOTAL_BYTES = 16 * 1024 * 1024;
export const MAX_OUTPUT_BYTES = 16 * 1024 * 1024;
export const MAX_PROMPT_LENGTH = 32_000;
export const MAX_MODEL_LENGTH = 256;
export const MAX_ASPECT_RATIO_LENGTH = 32;
export const MAX_TIMEOUT_MS = 10 * 60 * 1000;
export const DEFAULT_TIMEOUT_MS = 2 * 60 * 1000;
export const MAX_PROTOCOL_BYTES = 24 * 1024 * 1024;

const IMAGE_MIME_PATTERN = /^image\/[A-Za-z0-9.+-]+$/;

const MODEL_PATTERN = /^[a-z0-9][a-z0-9._-]{0,63}\/[a-z0-9][a-z0-9._:-]{0,191}$/;
const ASPECT_RATIO_PATTERN = /^(?:[1-9][0-9]{0,3}):(?:[1-9][0-9]{0,3})$/;
const BASE64_PATTERN = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;
// Natural-language prompts may contain line breaks, carriage returns, and
// tabs. Only NUL and non-whitespace control characters are rejected.
const PROMPT_FORBIDDEN_CONTROL_PATTERN = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/;

export class DriverProtocolError extends Error {
  readonly code: SafeErrorCode;

  constructor(code: SafeErrorCode, message: string) {
    super(message);
    this.name = "DriverProtocolError";
    this.code = code;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function rejectUnknownKeys(value: Record<string, unknown>, allowed: ReadonlySet<string>): void {
  for (const key of Object.keys(value)) {
    if (!allowed.has(key)) {
      // Do not include attacker-controlled values in a protocol error.
      throw new DriverProtocolError("invalid_request", "request contains an unsupported field");
    }
  }
}

function decodeBase64(value: unknown, maxBytes: number): Uint8Array {
  if (typeof value !== "string" || value.length === 0 || value.length % 4 !== 0 || !BASE64_PATTERN.test(value)) {
    throw new DriverProtocolError("invalid_request", "image reference base64 is invalid");
  }

  let bytes: Buffer;
  try {
    bytes = Buffer.from(value, "base64");
  } catch {
    throw new DriverProtocolError("invalid_request", "image reference base64 is invalid");
  }

  // Buffer.from is deliberately permissive; round-tripping enforces canonical
  // padding and rejects values with ignored trailing characters.
  if (bytes.length === 0 || bytes.toString("base64") !== value) {
    throw new DriverProtocolError("invalid_request", "image reference base64 is invalid");
  }
  if (bytes.byteLength > maxBytes) {
    throw new DriverProtocolError("input_too_large", "image reference exceeds the byte limit");
  }
  return new Uint8Array(bytes);
}

function decodeReferenceBase64(value: unknown): Uint8Array {
  return decodeBase64(value, MAX_REFERENCE_BYTES);
}

function validateImageReference(value: unknown): { bytes: Uint8Array; mime: string } {
  if (!isRecord(value)) {
    throw new DriverProtocolError("invalid_request", "image reference must be an object");
  }
  rejectUnknownKeys(value, new Set(["base64", "mime"]));

  const mime = value.mime;
  if (typeof mime !== "string" || mime !== mime.toLowerCase() || !IMAGE_MIME_PATTERN.test(mime)) {
    throw new DriverProtocolError("invalid_request", "image reference MIME type is invalid");
  }

  return { bytes: decodeReferenceBase64(value.base64), mime };
}

function validateModel(value: unknown): string {
  if (typeof value !== "string" || value.length === 0 || value.length > MAX_MODEL_LENGTH || !MODEL_PATTERN.test(value)) {
    throw new DriverProtocolError("invalid_request", "model must be an AI Gateway creator/model identifier");
  }
  return value;
}

function validatePrompt(value: unknown): string {
  if (typeof value !== "string" || value.trim().length === 0 || value.length > MAX_PROMPT_LENGTH || PROMPT_FORBIDDEN_CONTROL_PATTERN.test(value)) {
    throw new DriverProtocolError("invalid_request", "prompt is invalid");
  }
  return value;
}

function validateAspectRatio(value: unknown): `${number}:${number}` | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || value.length > MAX_ASPECT_RATIO_LENGTH || !ASPECT_RATIO_PATTERN.test(value)) {
    throw new DriverProtocolError("invalid_request", "aspectRatio is invalid");
  }
  return value as `${number}:${number}`;
}

function validateTimeout(value: unknown): number {
  if (value === undefined) return DEFAULT_TIMEOUT_MS;
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1 || value > MAX_TIMEOUT_MS) {
    throw new DriverProtocolError("invalid_request", "timeout is invalid");
  }
  return value;
}

/** Validate and decode the wire object without accepting paths, URLs, or provider data. */
export function validateRequest(value: unknown): ValidatedImageGenerationRequest {
  if (!isRecord(value)) {
    throw new DriverProtocolError("invalid_request", "request must be a JSON object");
  }
  rejectUnknownKeys(value, new Set(["model", "prompt", "images", "aspectRatio", "timeout"]));

  const model = validateModel(value.model);
  const prompt = validatePrompt(value.prompt);
  const rawImages = value.images;
  if (rawImages !== undefined && !Array.isArray(rawImages)) {
    throw new DriverProtocolError("invalid_request", "images must be an array");
  }
  if (rawImages !== undefined && rawImages.length > MAX_REFERENCE_COUNT) {
    throw new DriverProtocolError("invalid_request", "at most three image references are supported");
  }
  const images = (rawImages ?? []).map(validateImageReference);
  const totalBytes = images.reduce((total, image) => total + image.bytes.byteLength, 0);
  if (totalBytes > MAX_REFERENCE_TOTAL_BYTES) {
    throw new DriverProtocolError("input_too_large", "image references exceed the total byte limit");
  }

  return {
    model,
    prompt,
    images,
    aspectRatio: validateAspectRatio(value.aspectRatio),
    timeout: validateTimeout(value.timeout),
  };
}

export function safeFailure(code: SafeErrorCode, message: string): ImageGenerationFailure {
  return { ok: false, error: { code, message } };
}

export function safeErrorResponse(error: unknown): ImageGenerationFailure {
  if (error instanceof DriverProtocolError) return safeFailure(error.code, error.message);
  return safeFailure("generation_failed", "image generation failed");
}

export function sanitizeUsage(value: unknown): SafeUsage {
  const output: SafeUsage = { imagesGenerated: 1 };
  if (!isRecord(value)) return output;
  for (const key of ["inputTokens", "outputTokens", "totalTokens"] as const) {
    const candidate = value[key];
    if (typeof candidate === "number" && Number.isSafeInteger(candidate) && candidate >= 0) {
      output[key] = candidate;
    }
  }
  const generated = value.imagesGenerated;
  if (typeof generated === "number" && Number.isSafeInteger(generated) && generated >= 1 && generated <= 1_000) {
    output.imagesGenerated = generated;
  }
  return output;
}

export function validateOutputImage(value: unknown): { base64: string; mime: string } {
  if (!isRecord(value)) {
    throw new Error("generated image is unavailable");
  }
  const rawBase64 = value.base64;
  const rawBytes = value.uint8Array;
  const mime = value.mediaType ?? value.mime;
  if (typeof mime !== "string" || !IMAGE_MIME_PATTERN.test(mime) || (typeof rawBase64 !== "string" && !(rawBytes instanceof Uint8Array))) {
    throw new Error("generated image is invalid");
  }
  const base64 = typeof rawBase64 === "string" ? rawBase64 : Buffer.from(rawBytes as Uint8Array).toString("base64");
  try {
    decodeBase64(base64, MAX_OUTPUT_BYTES);
  } catch {
    // Provider output is never reflected as a client-facing validation error.
    throw new Error("generated image is invalid");
  }
  return { base64, mime: mime.toLowerCase() };
}
