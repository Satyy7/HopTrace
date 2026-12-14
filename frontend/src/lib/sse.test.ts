import assert from "node:assert/strict";
import { test } from "node:test";

import { SseParser } from "./sse.ts";

test("parses named events with JSON data", () => {
  const parser = new SseParser();
  const messages = parser.push('event: route\ndata: {"a": 1}\n\nevent: done\ndata: {}\n\n');
  assert.deepEqual(messages, [
    { event: "route", data: '{"a": 1}' },
    { event: "done", data: "{}" },
  ]);
});

test("joins chunks split anywhere, including inside a line ending", () => {
  const parser = new SseParser();
  const text = "event: answer\r\ndata: {\"answer\": \"Yes\"}\r\n\r\n";
  const messages = [...text].flatMap((char) => parser.push(char));
  assert.deepEqual(messages, [{ event: "answer", data: '{"answer": "Yes"}' }]);
});

test("keeps an unfinished event until its blank line arrives", () => {
  const parser = new SseParser();
  assert.deepEqual(parser.push("event: retrieve\ndata: {}\n"), []);
  assert.deepEqual(parser.push("\n"), [{ event: "retrieve", data: "{}" }]);
});

test("joins multi-line data and defaults the event name", () => {
  const parser = new SseParser();
  assert.deepEqual(parser.push("data: one\ndata: two\n\n"), [
    { event: "message", data: "one\ntwo" },
  ]);
});

test("skips comments and blocks without data", () => {
  const parser = new SseParser();
  assert.deepEqual(parser.push(": ping\n\nevent: idle\n\nid: 3\n\n"), []);
});

test("keeps colons inside the value", () => {
  const parser = new SseParser();
  assert.deepEqual(parser.push('data: {"t": "10:30"}\n\n'), [
    { event: "message", data: '{"t": "10:30"}' },
  ]);
});
