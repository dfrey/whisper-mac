import { execFile } from "child_process";
import { join } from "path";
import { existsSync } from "fs";
import { NotificationService } from "./NotificationService";
import { systemPreferences, clipboard } from "electron";
import { macInput } from "../native/MacInput";

interface ProcessResult {
  success: boolean;
  output?: string;
  error?: string;
}

type FocusedElementDetails = {
  application: string;
  role: string | null;
  subrole: string | null;
  identifier: string | null;
  value: string | null;
};

function normalizeForPasteCheck(value: string): string {
  return value.normalize("NFC").replace(/\s+/g, " ").trim();
}

function countOccurrences(value: string, needle: string): number {
  if (!needle) return 0;
  let count = 0;
  let offset = 0;
  while ((offset = value.indexOf(needle, offset)) !== -1) {
    count++;
    offset += needle.length;
  }
  return count;
}

function hasSameFocusedElement(
  before: FocusedElementDetails,
  after: FocusedElementDetails,
): boolean {
  if (
    before.application !== after.application ||
    before.role !== after.role ||
    before.subrole !== after.subrole
  ) return false;
  return !before.identifier || !after.identifier || before.identifier === after.identifier;
}

export class TextInjectionService {
  private static readonly TIMEOUT_MS = 10000;

  private accessibilityEnabled: boolean | null = null;
  private injectUtilPath: string | null = null;
  private notificationService: NotificationService;

  constructor(notificationService?: NotificationService) {
    this.notificationService = notificationService || new NotificationService();
  }

  async insertText(text: string): Promise<void> {
    if (!text?.trim()) {
      console.error("insertText: Provided text is empty or whitespace");
      throw new Error("Text cannot be empty");
    }

    try {
      console.log("insertText: Checking accessibility permissions");
      const hasAccessibility = await this.checkAccessibilityPermissions();

      if (!hasAccessibility) {
        console.log(
          "insertText: Accessibility not enabled, copying to clipboard only",
        );
        await this.copyToClipboardOnly(text);
        return;
      }

      if (macInput && typeof macInput.injectText === "function") {
        let pasteTarget = "unknown";
        let focusedBefore: FocusedElementDetails | null = null;
        try {
          // Native helper returns `window title|application name`; don't log the
          // dictated text, only where the simulated paste is being sent.
          pasteTarget = macInput.getWindowAppDetails?.() || pasteTarget;
          focusedBefore = macInput.getFocusedElementDetails?.() || null;
        } catch (targetError) {
          console.warn("insertText: Could not inspect focused element:", targetError);
        }
        console.log(`insertText: Native paste target (window|app): ${pasteTarget}`);
        console.log("insertText: Focused element before paste:", JSON.stringify({
          application: focusedBefore?.application || null,
          role: focusedBefore?.role || null,
          subrole: focusedBefore?.subrole || null,
          hasIdentifier: Boolean(focusedBefore?.identifier),
          valueAvailable: typeof focusedBefore?.value === "string",
        }));
        const injectionStartedAt = Date.now();
        macInput.injectText(text);
        console.log(
          `insertText: Native paste routine returned after ${Date.now() - injectionStartedAt}ms`,
        );
        await this.delay(150);
        let focusedAfter: FocusedElementDetails | null = null;
        try {
          focusedAfter = macInput.getFocusedElementDetails?.() || null;
        } catch (targetError) {
          console.warn("insertText: Could not inspect focused element after paste:", targetError);
        }

        let verification = "unavailable";
        if (focusedBefore && focusedAfter) {
          if (!hasSameFocusedElement(focusedBefore, focusedAfter)) {
            verification = "target-changed";
          } else if (
            typeof focusedBefore.value === "string" &&
            typeof focusedAfter.value === "string"
          ) {
            const beforeValue = normalizeForPasteCheck(focusedBefore.value);
            const afterValue = normalizeForPasteCheck(focusedAfter.value);
            const expectedText = normalizeForPasteCheck(text);
            const appearedMoreOften =
              countOccurrences(afterValue, expectedText) >
              countOccurrences(beforeValue, expectedText);
            verification = appearedMoreOften
              ? "confirmed"
              : beforeValue === afterValue
                ? "unchanged"
                : "changed-no-match";
          }
        }
        console.log("insertText: Focused element after paste:", JSON.stringify({
          application: focusedAfter?.application || null,
          role: focusedAfter?.role || null,
          subrole: focusedAfter?.subrole || null,
          hasIdentifier: Boolean(focusedAfter?.identifier),
          valueAvailable: typeof focusedAfter?.value === "string",
        }));
        console.log(`insertText: Paste verification: ${verification}`);
        return;
      }

      // Fallback if native addon method missing (rare case)
      if (macInput && typeof macInput.pasteCommandV === "function") {
        console.log(
          "insertText: Using macInput.pasteCommandV with injectTextInProcess",
        );
        await this.injectTextInProcess(text);
        return;
      }

      console.log("insertText: Fallback to copyToClipboardOnly");
      await this.copyToClipboardOnly(text);
    } catch (error) {
      console.error("Text insertion failed:", error);
      throw new Error(
        `Failed to insert text: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    }
  }

  private async injectTextInProcess(text: string): Promise<void> {
    const backup = await this.backupClipboard();
    try {
      const copied = await this.copyToClipboard(text);
      if (!copied) throw new Error("Failed to copy to clipboard");

      // Small delay to ensure clipboard is updated
      await this.delay(200);

      const current = await this.readClipboard();
      // Basic verification
      if (current !== text) {
        console.warn(
          "Clipboard content verification failed, attempting paste anyway",
        );
      }

      macInput.pasteCommandV?.();
      await this.delay(300);
    } finally {
      await this.restoreClipboard(backup);
    }
  }

  private async copyToClipboardOnly(text: string): Promise<void> {
    try {
      if (macInput?.copyToClipboard) {
        const ok = macInput.copyToClipboard(text);
        if (ok) {
          // Clipboard notification is informational and must not hold the
          // dictation flow open if macOS never reports that it was shown.
          void this.notificationService.sendClipboardNotification();
          return;
        }
      }
    } catch {}

    // Fallback to Electron clipboard
    clipboard.writeText(text);
    void this.notificationService.sendClipboardNotification();
  }

  async checkAccessibilityPermissions(
    options: { forceCheck?: boolean } = {},
  ): Promise<boolean> {
    const { forceCheck = false } = options;

    console.log("TextInjectionService.checkAccessibilityPermissions:", {
      cache: this.accessibilityEnabled,
      forceCheck,
    });

    if (!forceCheck && this.accessibilityEnabled !== null) {
      return this.accessibilityEnabled;
    }

    try {
      const startedAt = Date.now();
      let enabled: boolean;

      if (macInput?.checkPermissions) {
        enabled = macInput.checkPermissions();
      } else {
        enabled = systemPreferences.isTrustedAccessibilityClient(false);
      }

      const durationMs = Date.now() - startedAt;
      this.accessibilityEnabled = Boolean(enabled);
      console.log(
        "TextInjectionService.checkAccessibilityPermissions result:",
        { enabled: this.accessibilityEnabled, durationMs, forceCheck },
      );
      return this.accessibilityEnabled;
    } catch (error) {
      console.warn(
        "TextInjectionService.checkAccessibilityPermissions failed:",
        error,
      );
      this.accessibilityEnabled = false;
      return false;
    }
  }

  async checkAccessibilityPermissionsWithPrompt(): Promise<boolean> {
    console.log(
      "TextInjectionService.checkAccessibilityPermissionsWithPrompt: prompting user",
    );

    try {
      const startedAt = Date.now();
      let enabled: boolean;

      if (macInput?.checkPermissionsWithPrompt) {
        enabled = macInput.checkPermissionsWithPrompt(true);
      } else {
        enabled = systemPreferences.isTrustedAccessibilityClient(true);
      }

      const durationMs = Date.now() - startedAt;
      this.accessibilityEnabled = Boolean(enabled);
      console.log(
        "TextInjectionService.checkAccessibilityPermissionsWithPrompt result:",
        { enabled: this.accessibilityEnabled, durationMs },
      );
      return this.accessibilityEnabled;
    } catch (error) {
      console.warn(
        "TextInjectionService.checkAccessibilityPermissionsWithPrompt failed:",
        error,
      );
      this.accessibilityEnabled = false;
      return false;
    }
  }

  private async executeProcess(
    command: string,
    args: string[],
  ): Promise<ProcessResult> {
    return new Promise((resolve) => {
      const process = execFile(
        command,
        args,
        { timeout: TextInjectionService.TIMEOUT_MS },
        (error, stdout, stderr) => {
          if (error) {
            resolve({
              success: false,
              error: stderr || error.message,
              output: stdout,
            });
          } else {
            resolve({
              success: true,
              output: stdout,
              error: stderr,
            });
          }
        },
      );

      process.on("error", (error) => {
        resolve({
          success: false,
          error: error.message,
        });
      });
    });
  }

  async ensureAccessibilityPermissions(): Promise<boolean> {
    console.log("TextInjectionService.ensureAccessibilityPermissions invoked");
    const hasAccessibility = await this.checkAccessibilityPermissions();

    if (!hasAccessibility) {
      console.log(
        "TextInjectionService.ensureAccessibilityPermissions showing instructions",
      );
      await this.showAccessibilityInstructions();
    }

    return hasAccessibility;
  }

  private async showAccessibilityInstructions(): Promise<void> {
    const script = `
      display dialog "WhisperMac needs accessibility permissions to automatically paste text.

To enable:
1. Click 'Open System Preferences' below
2. Go to Privacy & Security > Accessibility
3. Click the lock icon and enter your password
4. Add WhisperMac to the list of allowed apps
5. Return to this window and click 'Check Permission'

The app will automatically detect when permissions are enabled." buttons {"Open System Preferences", "OK"} default button "Open System Preferences" with title "Accessibility Permissions Required"
    `;

    try {
      const result = await this.executeProcess("osascript", ["-e", script]);

      if (
        result.success &&
        result.output?.includes("Open System Preferences")
      ) {
        await this.openSystemPreferences();
      }
    } catch (error) {
      console.error("Failed to show accessibility instructions:", error);
      await this.notificationService.sendErrorNotification(
        "Accessibility permissions required - check System Preferences",
      );
    }
  }

  private async openSystemPreferences(): Promise<void> {
    const script = `
      tell application "System Preferences"
        activate
        set current pane to pane id "com.apple.preference.security"
      end tell
    `;

    try {
      const result = await this.executeProcess("osascript", ["-e", script]);
      if (!result.success) {
        throw new Error(`AppleScript failed: ${result.error}`);
      }
    } catch (error) {
      console.error("Failed to open System Preferences:", error);
      await this.notificationService.sendErrorNotification(
        "Failed to open System Preferences",
      );
    }
  }

  resetAccessibilityCache(): void {
    console.log("TextInjectionService.resetAccessibilityCache called");
    this.accessibilityEnabled = null;
  }

  private async backupClipboard(): Promise<string | null> {
    try {
      return clipboard.readText() ?? null;
    } catch {
      return null;
    }
  }

  private async restoreClipboard(backup: string | null): Promise<void> {
    try {
      if (backup === null) {
        clipboard.clear();
      } else {
        clipboard.writeText(backup);
      }
    } catch {}
  }

  private async copyToClipboard(text: string): Promise<boolean> {
    try {
      clipboard.writeText(text);
      return true;
    } catch {
      return false;
    }
  }

  private async readClipboard(): Promise<string | null> {
    try {
      return clipboard.readText() ?? null;
    } catch {
      return null;
    }
  }

  private async delay(ms: number): Promise<void> {
    await new Promise((r) => setTimeout(r, ms));
  }
}
