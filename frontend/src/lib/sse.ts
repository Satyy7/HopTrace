/**
 * A parser for server-sent events read from a fetch body. EventSource cannot send a POST
 * body, so the Playground reads the stream itself and feeds the text to this parser.
 */

/** One event: its name ("message" when the server gave none) and its data lines joined. */
export interface SseMessage {
  event: string;
  data: string;
}

/** Turns chunks of an event stream, split anywhere, into whole events. */
export class SseParser {
  private buffer = "";
  private pendingCr = false;

  /** Add a chunk of text; returns the events it completes, in order. */
  push(chunk: string): SseMessage[] {
    // A CR at the end of a chunk may be the first half of a CRLF: decide on the next chunk.
    let text = (this.pendingCr ? "\r" : "") + chunk;
    this.pendingCr = text.endsWith("\r");
    if (this.pendingCr) text = text.slice(0, -1);
    this.buffer += text.replace(/\r\n?/g, "\n");
    const messages: SseMessage[] = [];
    let end: number;
    while ((end = this.buffer.indexOf("\n\n")) !== -1) {
      const block = this.buffer.slice(0, end);
      this.buffer = this.buffer.slice(end + 2);
      const message = parseBlock(block);
      if (message) messages.push(message);
    }
    return messages;
  }
}

/** One block of field lines; null for a block with no data (comments, keep-alives). */
function parseBlock(block: string): SseMessage | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line === "" || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    const value = colon === -1 ? "" : line.slice(colon + 1).replace(/^ /, "");
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  return data.length ? { event, data: data.join("\n") } : null;
}
