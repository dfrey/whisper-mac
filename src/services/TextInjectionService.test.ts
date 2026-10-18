import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import ts from "typescript";

function loadTextInjectionService(dependencies: Record<string, any>, logs: string[]) {
  const exports: Record<string, any> = {};
  const { outputText } = ts.transpileModule(
    readFileSync(new URL("./TextInjectionService.ts", import.meta.url), "utf8"),
    { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } },
  );
  runInNewContext(outputText, {
    exports,
    require: (name: string) => dependencies[name] || {},
    console: {
      log: (...values: any[]) => logs.push(values.map(String).join(" ")),
      warn: (...values: any[]) => logs.push(values.map(String).join(" ")),
      error: (...values: any[]) => logs.push(values.map(String).join(" ")),
    },
    Date,
  });
  return exports.TextInjectionService;
}

test("paste verification reports accepted text without logging field contents", async () => {
  const logs: string[] = [];
  let focused = {
    application: "Google Chrome",
    role: "AXTextArea",
    subrole: null,
    identifier: "message-body",
    value: "",
  };
  const macInput = {
    checkPermissions: () => true,
    getWindowAppDetails: () => "Zimbra - Google Chrome|Google Chrome",
    getFocusedElementDetails: () => ({ ...focused }),
    injectText: (text: string) => { focused = { ...focused, value: `${focused.value}${text}` }; },
  };
  const TextInjectionService = loadTextInjectionService({
    "child_process": { execFile() {} },
    "path": { join() {} },
    "fs": { existsSync() {} },
    "./NotificationService": { NotificationService: class {} },
    "electron": { systemPreferences: {}, clipboard: {} },
    "../native/MacInput": { macInput },
  }, logs);
  const service = new TextInjectionService();
  service.delay = async () => {};

  await service.insertText("sensitive dictated text");

  expect(logs.some((line) => line.includes("Paste verification: confirmed"))).toBe(true);
  expect(logs.join("\n")).not.toContain("sensitive dictated text");
});

test("paste verification distinguishes unchanged and unsupported field values", async () => {
  for (const value of ["", null]) {
    const logs: string[] = [];
    let focused = {
      application: "Google Chrome",
      role: "AXTextField",
      subrole: null,
      identifier: "recipient",
      value,
    };
    const TextInjectionService = loadTextInjectionService({
      "child_process": { execFile() {} },
      "path": { join() {} },
      "fs": { existsSync() {} },
      "./NotificationService": { NotificationService: class {} },
      "electron": { systemPreferences: {}, clipboard: {} },
      "../native/MacInput": { macInput: {
        checkPermissions: () => true,
        getWindowAppDetails: () => "Zimbra - Google Chrome|Google Chrome",
        getFocusedElementDetails: () => ({ ...focused }),
        injectText() {},
      } },
    }, logs);
    const service = new TextInjectionService();
    service.delay = async () => {};

    await service.insertText("address test");

    const expected = value === null ? "unavailable" : "unchanged";
    expect(logs.some((line) => line.includes(`Paste verification: ${expected}`))).toBe(true);
  }
});
