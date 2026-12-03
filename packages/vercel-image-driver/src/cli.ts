import { pathToFileURL } from "node:url";
import { generateImageRequest, type DriverDependencies } from "./driver.js";
import {
  DriverProtocolError,
  MAX_PROTOCOL_BYTES,
  safeErrorResponse,
  type DriverResponse,
} from "./protocol.js";

export interface CliOptions extends DriverDependencies {
  input?: NodeJS.ReadableStream;
  output?: NodeJS.WritableStream;
}

async function readRequest(input: NodeJS.ReadableStream): Promise<unknown> {
  let text = "";
  let bytes = 0;
  for await (const chunk of input) {
    const value = typeof chunk === "string" ? chunk : Buffer.from(chunk as Uint8Array).toString("utf8");
    bytes += Buffer.byteLength(value, "utf8");
    if (bytes > MAX_PROTOCOL_BYTES) {
      throw new DriverProtocolError("input_too_large", "request exceeds the protocol byte limit");
    }
    text += value;
  }
  if (text.trim().length === 0) throw new DriverProtocolError("invalid_request", "request is empty");
  try {
    return JSON.parse(text);
  } catch {
    throw new DriverProtocolError("invalid_request", "request is not valid JSON");
  }
}

function writeResponse(output: NodeJS.WritableStream, response: DriverResponse): void {
  // Exactly one newline-delimited JSON object is written; no provider object
  // or environment value is ever serialized here.
  output.write(`${JSON.stringify(response)}\n`);
}

export async function runCli(options: CliOptions = {}): Promise<number> {
  const input = options.input ?? process.stdin;
  const output = options.output ?? process.stdout;
  let response: DriverResponse;
  let exitCode = 0;
  try {
    response = await generateImageRequest(await readRequest(input), {
      generateImage: options.generateImage,
    });
    if (!response.ok) exitCode = 1;
  } catch (error) {
    response = safeErrorResponse(error);
    exitCode = 1;
  }
  writeResponse(output, response);
  return exitCode;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  void runCli().then((exitCode) => {
    process.exitCode = exitCode;
  });
}
