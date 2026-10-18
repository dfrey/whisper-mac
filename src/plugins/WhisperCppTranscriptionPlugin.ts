import { spawn, ChildProcess } from "child_process";
import {
  unlinkSync,
  existsSync,
  readFileSync,
  readdirSync,
  statSync,
} from "fs";
import { join } from "path";
import { arch, platform } from "os";
import { v4 as uuidv4 } from "uuid";
import { AppConfig } from "../config/AppConfig";
import { FileSystemService } from "../services/FileSystemService";
import {
  Segment,
  TranscribedSegment,
  InProgressSegment,
  SegmentUpdate,
} from "../types/SegmentTypes";
import {
  BaseTranscriptionPlugin,
  TranscriptionSetupProgress,
  PluginSchemaItem,
  PluginUIFunctions,
} from "./TranscriptionPlugin";
import { resolveWhisperPrompt, WHISPER_PROMPT_MODES } from "../prompts/whisperPresets";

/**
 * Whisper.cpp transcription plugin
 */
export class WhisperCppTranscriptionPlugin extends BaseTranscriptionPlugin {
  readonly name = "whisper-cpp";
  readonly displayName = "Whisper.cpp";
  readonly version = "1.7.6";
  readonly description =
    "High-performance C++ implementation of OpenAI Whisper for local transcription";
  readonly supportsRealtime = true;
  readonly supportsBatchProcessing = true;

  private config: AppConfig;
  private sessionUid: string = "";
  private currentSegments: Segment[] = [];
  private whisperBinaryPath: string;
  private modelPath: string = "";
  private isAppleSilicon: boolean;
  private resolvedBinaryPath: string;
  private warmupTimer: NodeJS.Timeout | null = null;
  private isWarmupRunning = false;
  private isWindowVisible = false;
  private isCurrentlyTranscribing = false;
  private useCoreML = false;
  private static readonly TRANSCRIPTION_TIMEOUT_MS = 180_000;
  private static readonly EXTENDED_TRANSCRIPTION_TIMEOUT_MS = 1_200_000;
  private static readonly COREML_FIRST_RUN_MESSAGE =
    "first run on a device may take a while";
  private readonly coreMLInitializedModels = new Set<string>();
  private whisperProcessQueue: Promise<void> = Promise.resolve();
  private workController = new AbortController();
  private warmupController: AbortController | null = null;
  private audioJobs = 0;
  private warmupFailedModel: string | null = null;

  isWarmingUp(): boolean {
    return this.isWarmupRunning;
  }

  async waitForWarmup(): Promise<void> {
    const modelPath = this.modelPath;
    if (this.isWarmupRunning) {
      await new Promise<void>((resolve) => {
        const onState = (warmingUp: boolean) => {
          if (!warmingUp) {
            this.off("warmup-state-changed", onState);
            resolve();
          }
        };
        this.on("warmup-state-changed", onState);
      });
    }
    if (this.warmupFailedModel === modelPath) {
      throw new Error("Model warm-up failed. Select another model or try again.");
    }
  }

  private cancelPendingWork(): void {
    this.workController.abort();
    this.warmupController?.abort();
    this.workController = new AbortController();
    this.audioJobs = 0;
    this.isCurrentlyTranscribing = false;
  }

  constructor(config: AppConfig) {
    super();
    this.config = config;
    this.isAppleSilicon = arch() === "arm64" && platform() === "darwin";
    this.whisperBinaryPath = this.resolveWhisperBinaryPath(); // Keep for backward compatibility
    // Don't set modelPath here - wait for options to be applied
    this.resolvedBinaryPath = this.getBinaryPath(); // Resolve once and store

    // Default to processing segments individually, will be updated when options are set
    const defaultRunOnAll = false;
    this.setActivationCriteria({
      runOnAll: defaultRunOnAll,
      skipTransformation: false,
    });

    this.useCoreML = false;
  }

  /**
   * Define fallback chain for Whisper.cpp plugin
   * Prefer offline plugins: Vosk first, then YAP as lightweight fallback
   */
  getFallbackChain(): string[] {
    return ["vosk", "yap"];
  }

  private resolveWhisperBinaryPath(): string {
    // On Apple Silicon, prefer Metal version if available
    if (this.isAppleSilicon) {
      // Try production bundled Metal path first
      const packagedMetalPath = join(
        process.resourcesPath,
        "whisper-cpp",
        "whisper-cli-metal",
      );
      if (existsSync(packagedMetalPath)) {
        return packagedMetalPath;
      }

      // Fall back to development vendor Metal path
      const devMetalPath = join(
        process.cwd(),
        "vendor",
        "whisper-cpp",
        "whisper-cli-metal",
      );
      if (existsSync(devMetalPath)) {
        return devMetalPath;
      }
    }

    // Try production bundled path first
    const packagedPath = join(
      process.resourcesPath,
      "whisper-cpp",
      "whisper-cli",
    );
    if (existsSync(packagedPath)) {
      return packagedPath;
    }

    // Fall back to development vendor path
    const devPath = join(process.cwd(), "vendor", "whisper-cpp", "whisper-cli");
    if (existsSync(devPath)) {
      return devPath;
    }

    // Fall back to system whisper-cli (if installed)
    return "whisper-cli";
  }

  private resolveModelPath(): string {
    // Get model from plugin options with fallback to default
    const modelName = this.options.model || "ggml-base.en.bin";

    // Models are now stored directly as files in the models directory
    const userModelPath = join(this.config.getModelsDir(), modelName);
    if (existsSync(userModelPath)) {
      return userModelPath;
    }

    // Try production bundled path first
    const packagedPath = join(
      process.resourcesPath,
      "whisper-cpp",
      "models",
      modelName,
    );
    if (existsSync(packagedPath)) {
      return packagedPath;
    }

    // Fall back to development vendor path
    const devPath = join(
      process.cwd(),
      "vendor",
      "whisper-cpp",
      "models",
      modelName,
    );
    if (existsSync(devPath)) {
      return devPath;
    }

    // Return expected path for download
    return userModelPath;
  }

  async isBinaryAvailable(): Promise<boolean> {
    try {
      // Check if whisper binary exists and is executable
      return new Promise((resolve) => {
        const whisperProcess = spawn(this.resolvedBinaryPath, ["--help"], {
          stdio: ["ignore", "pipe", "pipe"],
        });
        console.log(
          "Whisper.cpp binary check started",
          this.resolvedBinaryPath,
        );

        let hasOutput = false;
        whisperProcess.stdout?.on("data", (data) => {
          hasOutput = true;
          resolve(true);
        });
        whisperProcess.stderr?.on("data", (data) => {
          hasOutput = true;
          resolve(true);
        });

        whisperProcess.on("close", (code) => {
          console.log("Whisper.cpp binary check closed with code:", {
            code,
            hasOutput,
          });
          resolve(code === 0); // Some versions return 1 for --help
        });

        whisperProcess.on("error", (error) => {
          console.log("Whisper.cpp binary check failed:", error.message);
          resolve(false);
        });

        // Timeout after 5 seconds with cleanup
        const timeout = setTimeout(() => {
          if (!whisperProcess.killed) {
            console.log("Whisper.cpp binary check timed out");
            whisperProcess.kill();
            resolve(false);
          }
        }, 5000);

        whisperProcess.on("close", () => clearTimeout(timeout));
        whisperProcess.on("error", () => clearTimeout(timeout));
      });
    } catch (error) {
      console.error("Whisper.cpp binary availability check failed:", error);
      return false;
    }
  }

  async isAvailable(): Promise<boolean> {
    return await this.isBinaryAvailable();
  }

  async startTranscription(
    onUpdate: (update: SegmentUpdate) => void,
    onProgress?: (progress: TranscriptionSetupProgress) => void,
    onLog?: (line: string) => void,
  ): Promise<void> {
    if (this.isRunning) {
      onLog?.("[Whisper.cpp Plugin] Service already running");
      onProgress?.({ status: "complete", message: "Whisper.cpp plugin ready" });
      return;
    }

    try {
      // Model path should already be set by the unified plugin system
      // Don't override it here

      onProgress?.({
        status: "starting",
        message: "Initializing Whisper.cpp plugin",
      });

      // Log which binary and Core ML model will be used
      const modelName = this.options.model || "ggml-base.en.bin";
      const coreMLPath = this.getCoreMLModelPath(modelName);

      if (this.isAppleSilicon) {
        if (coreMLPath) {
          onLog?.("[Whisper.cpp Plugin] Apple Metal acceleration enabled");
        } else {
          console.log("Core ML model not found, using regular binary");
          onLog?.(
            "[Whisper.cpp Plugin] Apple Metal acceleration not available",
          );
        }
      }

      this.setTranscriptionCallback(onUpdate);
      this.sessionUid = uuidv4();
      this.currentSegments = [];
      this.setRunning(true);

      onProgress?.({ status: "complete", message: "Whisper.cpp plugin ready" });
      onLog?.(
        "[Whisper.cpp Plugin] Service initialized and ready for audio segments",
      );
    } catch (error: any) {
      console.error("Failed to start Whisper.cpp plugin:", error);
      this.setRunning(false);
      onProgress?.({
        status: "error",
        message: `Failed to start plugin: ${error.message}`,
      });

      this.emit("error", error);
      throw error;
    }
  }

  async processAudioSegment(audioData: Float32Array): Promise<void> {
    if (!this.isRunning || !this.onTranscriptionCallback) {
      return;
    }

    const signal = this.workController.signal;
    const sessionUid = this.sessionUid;
    // Real speech has priority over speculative warm-up work.
    this.warmupController?.abort();
    this.audioJobs++;
    let tempAudioPath: string | null = null;
    try {
      this.isCurrentlyTranscribing = true;
      console.log(`Processing audio segment: ${audioData.length} samples`);

      // Show in-progress transcription synchronously before any async operations
      const inProgressSegment: InProgressSegment = {
        id: uuidv4(),
        type: "inprogress",
        text: "Transcribing...",
        timestamp: Date.now(),
      };

      this.currentSegments = [inProgressSegment];
      this.onTranscriptionCallback?.({
        segments: [...this.currentSegments],
        sessionUid: this.sessionUid,
      });

      // Create temporary WAV file for whisper.cpp
      tempAudioPath = await this.saveAudioAsWav(audioData);
      signal.throwIfAborted();

      // Transcribe with whisper.cpp
      const rawTranscription =
        await this.transcribeWithWhisperCpp(tempAudioPath, undefined, signal);
      if (signal.aborted || sessionUid !== this.sessionUid) return;

      // Use uniform post-processing API
      const postProcessed = this.postProcessTranscription(rawTranscription, {
        parseTimestamps: true,
        cleanText: true,
        extractConfidence: false,
      });

      // Create completed segment
      const completedSegment: TranscribedSegment = {
        id: uuidv4(),
        type: "transcribed",
        text: postProcessed.text,
        completed: true,
        timestamp: Date.now(),
        confidence: postProcessed.confidence ?? 0.95, // Whisper.cpp generally has good confidence
        start: postProcessed.start,
        end: postProcessed.end,
      };

      this.currentSegments = [completedSegment];
      if (this.onTranscriptionCallback) {
        this.onTranscriptionCallback({
          segments: [...this.currentSegments],
          sessionUid: this.sessionUid,
        });
      }
    } catch (error: any) {
      if (signal.aborted || sessionUid !== this.sessionUid) return;
      console.error("Failed to process audio segment:", error);
      throw error;
    } finally {
      if (tempAudioPath !== null) {
        // Clean up temp file
        try {
          unlinkSync(tempAudioPath);
        } catch (err) {
          console.warn("Failed to delete temp audio file:", err);
        }
      }
      if (signal === this.workController.signal) {
        this.audioJobs--;
        this.isCurrentlyTranscribing = this.audioJobs > 0;
      }
    }
  }

  async transcribeFile(filePath: string): Promise<string> {
    this.warmupController?.abort();
    const rawTranscription = await this.transcribeWithWhisperCpp(filePath);
    const postProcessed = this.postProcessTranscription(rawTranscription, {
      parseTimestamps: true,
      cleanText: true,
      extractConfidence: false,
    });
    return postProcessed.text;
  }

  async stopTranscription(): Promise<void> {
    console.log("=== Stopping Whisper.cpp transcription plugin ===");

    this.setRunning(false);
    this.cancelPendingWork();
    this.setTranscriptionCallback(null);
    this.currentSegments = [];
    this.isCurrentlyTranscribing = false;

    console.log("Whisper.cpp transcription plugin stopped");
  }

  async cleanup(): Promise<void> {
    // Prevent another warm-up from being scheduled while shutdown waits for
    // SIGTERM/SIGKILL and the child's close event.
    await this.onDeactivate();

    // Clean up temp directory
    try {
      const { readdirSync } = require("fs");
      const files = readdirSync(this.tempDir);
      for (const file of files) {
        unlinkSync(join(this.tempDir, file));
      }
    } catch (err) {
      console.warn("Failed to clean temp directory:", err);
    }
  }

  /**
   * Update the model path after model switch
   */
  updateModelPath(): void {
    this.modelPath = this.resolveModelPath();
    console.log(
      `WhisperCppTranscriptionPlugin: Updated model path to ${this.modelPath}`,
    );
  }

  /**
   * Download Core ML model for a given model name
   */
  async downloadCoreMLModel(modelName: string): Promise<string | null> {
    if (!this.isAppleSilicon) {
      console.log("Core ML models are only supported on Apple Silicon");
      return null;
    }

    // Strip quantization suffix if present (e.g., "ggml-base.en-q4_0.bin" -> "ggml-base.en")
    const baseModelName = modelName
      .replace(/-q[0-9A-Za-z_]+\.bin$/i, "")
      .replace(/\.bin$/, "");
    const coreMLModelName = `${baseModelName}-encoder.mlmodelc`;
    const coreMLZipName = `${coreMLModelName}.zip`;
    const coreMLUrl = `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/${coreMLZipName}`;
    const localZipPath = join(this.config.getModelsDir(), coreMLZipName);
    const localModelPath = join(this.config.getModelsDir(), coreMLModelName);

    // A partially extracted .mlmodelc directory is not usable by whisper.cpp.
    if (this.isCompiledCoreMLModelAvailable(localModelPath)) {
      console.log(`Core ML model ${coreMLModelName} already exists`);
      return localModelPath;
    }

    try {
      console.log(`Downloading Core ML model: ${coreMLModelName}`);

      await this.downloadFileWithProgress(coreMLUrl, localZipPath, coreMLModelName);

      // Extract the zip
      await this.extractZip(localZipPath, this.config.getModelsDir());

      // Clean up zip file
      unlinkSync(localZipPath);

      if (!this.isCompiledCoreMLModelAvailable(localModelPath)) {
        throw new Error(`Downloaded Core ML encoder is missing or incomplete: ${coreMLModelName}`);
      }

      console.log(`Core ML model ${coreMLModelName} downloaded successfully`);
      return localModelPath;
    } catch (error) {
      console.warn(
        `Failed to download Core ML model ${coreMLModelName}: ${error}`,
      );
      return null;
    }
  }



  /** Select the CoreML-enabled or regular Metal-capable binary from settings. */
  getBinaryPath(): string {
    if (this.isAppleSilicon && this.useCoreML) {
      // Try production bundled Metal path first
      const packagedMetalPath = join(
        process.resourcesPath,
        "whisper-cpp",
        "whisper-cli-metal",
      );
      if (existsSync(packagedMetalPath)) {
        return packagedMetalPath;
      }

      // Fall back to development vendor Metal path
      const devMetalPath = join(
        process.cwd(),
        "vendor",
        "whisper-cpp",
        "whisper-cli-metal",
      );
      if (existsSync(devMetalPath)) {
        return devMetalPath;
      }
    }

    // The regular whisper-cli build can still use Metal for GPU inference.
    // Only the separately named whisper-cli-metal build enables CoreML and
    // requires a matching .mlmodelc encoder. Do not let the generic resolver
    // select that CoreML build when CoreML is disabled.
    const packagedPath = join(
      process.resourcesPath,
      "whisper-cpp",
      "whisper-cli",
    );
    if (existsSync(packagedPath)) {
      return packagedPath;
    }

    const devPath = join(process.cwd(), "vendor", "whisper-cpp", "whisper-cli");
    if (existsSync(devPath)) {
      return devPath;
    }

    return "whisper-cli";
  }

  /**
   * Check if Core ML model exists for a given model name
   * @param modelName - The model name to check
   * @returns Path to Core ML model if it exists, null otherwise
   */
  getCoreMLModelPath(modelName: string): string | null {
    if (!this.isAppleSilicon) {
      return null;
    }

    // Strip quantization suffix if present (e.g., "ggml-base.en-q4_0.bin" -> "ggml-base.en")
    const baseModelName = modelName
      .replace(/-q[0-9A-Za-z_]+\.bin$/i, "")
      .replace(/\.bin$/, "");
    const coreMLModelName = `${baseModelName}-encoder.mlmodelc`;
    const coreMLModelPath = join(this.config.getModelsDir(), coreMLModelName);

    return this.isCompiledCoreMLModelAvailable(coreMLModelPath)
      ? coreMLModelPath
      : null;
  }

  private isCompiledCoreMLModelAvailable(modelPath: string): boolean {
    try {
      return statSync(modelPath).isDirectory() && readdirSync(modelPath).length > 0;
    } catch {
      return false;
    }
  }

  /** Ensure the selected model's Core ML encoder exists when Core ML is active. */
  private async ensureCoreMLEncoder(
    modelName: string,
    uiFunctions?: PluginUIFunctions,
  ): Promise<void> {
    if (!this.isAppleSilicon || !this.useCoreML) return;
    if (this.getCoreMLModelPath(modelName)) return;

    const message = `Downloading Core ML encoder for ${modelName}...`;
    this.setLoadingState(true, message);
    uiFunctions?.showProgress(message, 0);
    try {
      const encoderPath = await this.downloadCoreMLModel(modelName);
      if (!encoderPath || !this.isCompiledCoreMLModelAvailable(encoderPath)) {
        throw new Error(`Core ML encoder for ${modelName} is unavailable`);
      }
    } finally {
      this.setLoadingState(false);
      uiFunctions?.hideProgress();
    }
  }



  /**
   * Transcribe audio file using whisper.cpp CLI
   */
  private async transcribeWithWhisperCpp(
    audioPath: string,
    timeoutMs = WhisperCppTranscriptionPlugin.TRANSCRIPTION_TIMEOUT_MS,
    signal = this.workController.signal,
  ): Promise<string> {
  const modelPath = this.modelPath;
  const options = { ...this.options };
  const binaryPath = this.resolvedBinaryPath;
  // Only allow one whisper.cpp process at a time. In particular, don't let
  // a real transcription race with the Core ML warm-up/initialization.
  const previousProcess = this.whisperProcessQueue;

  let releaseLock!: () => void;
  this.whisperProcessQueue = new Promise<void>((resolve) => {
    releaseLock = resolve;
  });

  await previousProcess;

  try {
    signal.throwIfAborted();
    return await new Promise((resolve, reject) => {
      const args = [
        "--file",
        audioPath,
        "--model",
        modelPath,
        "--output-txt",
      ];

      // Whisper's --prompt is decoder context, not an instruction-following
      // prompt. Select a target-language preset or custom context explicitly.
      const whisperPrompt = resolveWhisperPrompt(options);
      if (whisperPrompt && whisperPrompt.trim()) {
        args.push("--prompt", whisperPrompt.trim());
      }

      // Add configuration options
      const language = options.language || "auto";
      args.push("--language", language);


      const threads = options.threads || 4;
      if (threads) {
        args.push("--threads", threads.toString());
      }

      console.log(
        `Running Whisper.cpp: ${binaryPath} ${args.join(" ")}`,
      );

      const whisperProcess = spawn(binaryPath, args, {
        stdio: ["ignore", "pipe", "pipe"],
      });

      let stdout = "";
      let stderr = "";
      let timedOut = false;

      let processError: Error | null = null;
      let forceKillTimeout: NodeJS.Timeout | null = null;
      let timeout: NodeJS.Timeout | null = null;
      let activeTimeoutMs = timeoutMs;
      const processStartedAt = Date.now();

      function isChildRunning() {
        return (
          whisperProcess.exitCode === null &&
          whisperProcess.signalCode === null
        );
      }
      const terminate = () => {
        if (isChildRunning() && forceKillTimeout === null) {
          whisperProcess.kill("SIGTERM");
          forceKillTimeout = setTimeout(() => {
            if (isChildRunning()) {
              console.error("Whisper.cpp did not terminate after SIGTERM; sending SIGKILL");
              whisperProcess.kill("SIGKILL");
            }
          }, 5000);
        }
      };
      signal.addEventListener("abort", terminate, { once: true });

      const onTimeout = () => {
        if (isChildRunning()) {
          timedOut = true;
          const timeoutSeconds = Math.round(activeTimeoutMs / 1000);
          console.error(`Whisper.cpp transcription timeout after ${timeoutSeconds} seconds`);
          terminate();
        }
      };
      const scheduleTimeout = () => {
        if (timeout !== null) clearTimeout(timeout);
        const remainingMs = Math.max(
          0,
          activeTimeoutMs - (Date.now() - processStartedAt),
        );
        timeout = setTimeout(onTimeout, remainingMs);
      };
      scheduleTimeout();

      whisperProcess.stdout?.on("data", (data) => {
        stdout += data.toString();
      });

      let initializationMessageShown = false;
      whisperProcess.stderr?.on("data", (data) => {
        stderr += data.toString();

        const isFirstCoreMLRunForModel =
          this.useCoreML && !this.coreMLInitializedModels.has(modelPath);
        if (
          isFirstCoreMLRunForModel &&
          stderr.includes(WhisperCppTranscriptionPlugin.COREML_FIRST_RUN_MESSAGE) &&
          activeTimeoutMs < WhisperCppTranscriptionPlugin.EXTENDED_TRANSCRIPTION_TIMEOUT_MS
        ) {
          activeTimeoutMs = WhisperCppTranscriptionPlugin.EXTENDED_TRANSCRIPTION_TIMEOUT_MS;
          scheduleTimeout();
          console.info(
            `Extending Whisper.cpp timeout to ${Math.round(activeTimeoutMs / 1000)} seconds for first Core ML initialization of ${modelPath}`,
          );
        }

        if (
          isFirstCoreMLRunForModel &&
          !initializationMessageShown &&
          stderr.includes(WhisperCppTranscriptionPlugin.COREML_FIRST_RUN_MESSAGE) &&
          !signal.aborted &&
          this.onTranscriptionCallback
        ) {
          initializationMessageShown = true;
          const statusSegment: InProgressSegment = {
            id: uuidv4(),
            type: "inprogress",
            text: "Initialization in progress. Please wait.",
            timestamp: Date.now(),
          };
          this.currentSegments = [statusSegment];
          this.onTranscriptionCallback({
            segments: [...this.currentSegments],
            sessionUid: this.sessionUid,
          });
        }
      });

      const clearAll = () => {
        if (timeout !== null) clearTimeout(timeout);
        signal.removeEventListener("abort", terminate);

        if (forceKillTimeout !== null) {
          clearTimeout(forceKillTimeout);
        }
      };

      whisperProcess.on("close", (code: number | null) => {
        if (signal.aborted) {
          reject(signal.reason);
          return;
        }
        if (timedOut) {
          const timeoutSeconds = Math.round(activeTimeoutMs / 1000);
          const maxDiagnosticChars = 16_384;
          const formatOutputTail = (label: string, output: string) => {
            const trimmedOutput = output.trim();
            if (!trimmedOutput) return `${label}: (no output captured)`;

            const truncated = trimmedOutput.length > maxDiagnosticChars;
            const tail = truncated
              ? trimmedOutput.slice(-maxDiagnosticChars)
              : trimmedOutput;
            const omittedChars = trimmedOutput.length - tail.length;
            return `${label} (${trimmedOutput.length} chars${truncated ? `; omitted first ${omittedChars}` : ""}):\n${tail}`;
          };

          // Whisper writes its useful initialization and inference diagnostics
          // to stderr. Keep a bounded tail so a hung process is diagnosable
          // without dumping arbitrarily large output into the application log.
          console.error(
            `Whisper.cpp timed-out process output:\n${formatOutputTail("stdout", stdout)}\n${formatOutputTail("stderr", stderr)}`,
          );
          reject(new Error(`Whisper.cpp transcription timeout after ${timeoutSeconds} seconds`));
          return;
        }

        if (processError !== null) {
          reject(processError);
          return;
        }

        if (code === 0) {
          if (this.useCoreML) {
            this.coreMLInitializedModels.add(modelPath);
          }
          const txtOutputPath = audioPath.replace(/\.[^/.]+$/, ".txt");

          try {
            const rawTranscription = readFileSync(txtOutputPath, "utf8").trim();
            unlinkSync(txtOutputPath);
            resolve(rawTranscription || "[No speech detected]");
          } catch (fileError) {
            const rawTranscription = stdout.trim();
            resolve(rawTranscription || "[No speech detected]");
          }
        } else {
          const error = new Error(`Whisper.cpp failed with code ${code}: ${stderr}`);
          console.error("Whisper.cpp error:", error.message);
          reject(error);
        }
      });

      whisperProcess.on("error", (error: Error) => {
        console.error("Whisper.cpp process error:", error);
        processError = error;

        // If spawn itself failed, there is no child process whose "close"
        // event we need to wait for.
        if (whisperProcess.pid === undefined) {
          clearAll();
          reject(error);
        }
      });

      // only cleaning up on close now.
      whisperProcess.on("close", clearAll);
    });

  } finally {
    releaseLock();
  }
}

  // New unified plugin system methods
  getSchema(): PluginSchemaItem[] {
    const whisperModels = [
      {
        value: "ggml-tiny.bin",
        label: "Tiny",
        description: "Fastest, least accurate - multilingual",
        size: "77.7 MB",
      },
      {
        value: "ggml-tiny.en.bin",
        label: "Tiny English",
        description: "English only, fastest option",
        size: "77.7 MB",
        supportedLanguages: ["en"],
      },
      {
        value: "ggml-tiny-q5_1.bin",
        label: "Tiny Quantized",
        description: "Smallest size, good quality",
        size: "32.2 MB",
      },
      {
        value: "ggml-tiny-q8_0.bin",
        label: "Tiny Q8",
        description: "Better quality than Q5_1",
        size: "43.5 MB",
      },
      {
        value: "ggml-base.bin",
        label: "Base",
        description: "Good balance of speed and accuracy",
        size: "148 MB",
      },
      {
        value: "ggml-base.en.bin",
        label: "Base English",
        description: "English only, recommended for most users",
        size: "148 MB",
        supportedLanguages: ["en"],
      },
      {
        value: "ggml-base-q5_1.bin",
        label: "Base Quantized",
        description: "Compact with good quality",
        size: "59.7 MB",
      },
      {
        value: "ggml-base-q8_0.bin",
        label: "Base Q8",
        description: "Higher quality quantized",
        size: "81.8 MB",
      },
      {
        value: "ggml-small.bin",
        label: "Small",
        description: "Higher accuracy, slower",
        size: "488 MB",
      },
      {
        value: "ggml-small.en.bin",
        label: "Small English",
        description: "English only, higher accuracy",
        size: "488 MB",
        supportedLanguages: ["en"],
      },
      {
        value: "ggml-medium.bin",
        label: "Medium",
        description: "Very accurate, much slower",
        size: "1.53 GB",
      },
      {
        value: "ggml-medium.en.bin",
        label: "Medium English",
        description: "English only, very accurate",
        size: "1.53 GB",
        supportedLanguages: ["en"],
      },
      {
        value: "ggml-large-v2.bin",
        label: "Large v2",
        description: "Excellent accuracy, very slow",
        size: "3.09 GB",
      },
      {
        value: "ggml-large-v3.bin",
        label: "Large v3",
        description: "Latest large model, best accuracy",
        size: "3.1 GB",
      },
      {
        value: "ggml-large-v3-turbo.bin",
        label: "Large v3 Turbo",
        description: "Fast large model, great balance",
        size: "1.62 GB",
      },
    ];

    const options: PluginSchemaItem[] = [
      {
        key: "model",
        type: "model-select",
        label: "Whisper Model",
        description: "Choose the Whisper model to use for transcription",
        default: "ggml-base.en.bin",
        category: "model",
        options: whisperModels,
        required: true,
      },
      {
        key: "language",
        type: "select",
        label: "Language",
        description:
          "Language for transcription (auto-detect if not specified)",
        default: "auto",
        category: "basic",
        options: [
          { value: "auto", label: "Auto-detect" },
          { value: "en", label: "English" },
          { value: "es", label: "Spanish" },
          { value: "fr", label: "French" },
          { value: "de", label: "German" },
          { value: "it", label: "Italian" },
          { value: "pt", label: "Portuguese" },
          { value: "ru", label: "Russian" },
          { value: "ja", label: "Japanese" },
          { value: "ko", label: "Korean" },
          { value: "zh", label: "Chinese" },
        ],
      },
      {
        key: "threads",
        type: "number",
        label: "Thread Count",
        description: "Number of threads to use for transcription",
        default: 4,
        min: 1,
        max: 16,
        category: "advanced",
      },
      {
        key: "promptMode",
        type: "select",
        label: "Whisper Prompt",
        description:
          "Choose no prompt, a built-in prompt in the selected transcription language, or your own prompt. Auto-detect uses no built-in prompt.",
        default: "none",
        category: "advanced",
        options: [
          { value: "none", label: "No prompt" },
          { value: "predefined", label: "Predefined prompt for selected language" },
          { value: "custom", label: "Custom prompt" },
        ],
      },
      {
        key: "prompt",
        type: "textarea",
        label: "Custom Transcription Prompt",
        description:
          "Optional text context sent to Whisper. Use the selected language; this is context, not an instruction for Whisper to follow.",
        default: "",
        category: "advanced",
        dependsOn: { key: "promptMode", value: "custom" },
      },
      {
        key: "runOnAll",
        type: "boolean",
        label: "Process All Audio Together",
        description:
          "When enabled, processes all audio segments together for better context. When disabled, processes each segment individually.",
        default: false,
        category: "advanced",
      },
    ];

    // Add Apple Metal option only on Apple Silicon
    if (this.isAppleSilicon) {
      options.push({
        key: "useCoreML",
        type: "boolean",
        label: "Use Apple Metal Acceleration",
        description:
          "Enable Apple Metal acceleration for faster transcription on Apple Silicon Macs",
        default: true,
        category: "advanced",
      });
    }

    return options;
  }

  getLanguageOptionsForModel(modelName = this.options.model) {
    const schema = this.getSchema();
    const languageOptions = schema.find((item) => item.key === "language")?.options || [];
    const modelOption = schema.find((item) => item.key === "model")?.options
      ?.find((option) => option.value === modelName);
    const supportedLanguages = modelOption?.supportedLanguages;

    if (!supportedLanguages) return languageOptions;
    return languageOptions.filter((option) =>
      option.value === "auto" || supportedLanguages.includes(option.value),
    );
  }

  selectLanguage(language: string): void {
    if (!this.getLanguageOptionsForModel().some((option) => option.value === language)) {
      throw new Error(`Language ${language} is not supported by model ${this.options.model}.`);
    }
    this.options = { ...this.options, language };
  }

  async validateOptions(
    options: Record<string, any>,
  ): Promise<{ valid: boolean; errors: string[] }> {
    const errors: string[] = [];

    if (options.model) {
      const validModels =
        this.getSchema()
          .find((opt) => opt.key === "model")
          ?.options?.map((opt) => opt.value) || [];
      if (!validModels.includes(options.model)) {
        errors.push(`Invalid model: ${options.model}`);
      }
    }

    if (options.threads !== undefined) {
      const threads = Number(options.threads);
      if (isNaN(threads) || threads < 1 || threads > 16) {
        errors.push("Thread count must be between 1 and 16");
      }
    }

    if (
      options.useCoreML !== undefined &&
      typeof options.useCoreML !== "boolean"
    ) {
      errors.push("Apple Metal acceleration must be true or false");
    }

    if (
      options.promptMode !== undefined &&
      !WHISPER_PROMPT_MODES.includes(options.promptMode)
    ) {
      errors.push("Whisper prompt mode must be none, predefined, or custom");
    }

    // Custom prompt content is passed only when custom mode is selected.
    if (options.prompt !== undefined && typeof options.prompt !== "string") {
      errors.push("Prompt must be a string");
    }

    if (
      options.runOnAll !== undefined &&
      typeof options.runOnAll !== "boolean"
    ) {
      errors.push("Process all audio together must be true or false");
    }

    return { valid: errors.length === 0, errors };
  }

  async onActivated(uiFunctions?: PluginUIFunctions): Promise<void> {
    this.cancelPendingWork();
    this.setActive(true);

    try {
      // Initialize useCoreML from options
      this.useCoreML =
        this.options.useCoreML !== undefined
          ? this.options.useCoreML
          : this.isAppleSilicon;
      this.resolvedBinaryPath = this.getBinaryPath();

      // Update activation criteria based on runOnAll option
      const runOnAll =
        this.options.runOnAll !== undefined
          ? this.options.runOnAll
          : (this.getSchema().find((opt) => opt.key === "runOnAll")?.default ??
            false);
      this.setActivationCriteria({
        runOnAll,
        skipTransformation: false,
      });

      // Get model from stored options (unified plugin system), fallback to default
      const modelName =
        this.options.model ||
        this.getSchema().find((opt) => opt.key === "model")?.default ||
        "ggml-base.en.bin";
      const modelPath = join(this.config.getModelsDir(), modelName);

      if (!existsSync(modelPath)) {
        const error = `Model ${modelName} not found. Please download it first.`;
        this.setError(error);
        throw new Error(error);
      }

      // The Core ML-enabled binary requires an encoder matching this exact
      // Whisper model. Ensure it before activation so inference does not fail
      // later inside whisper_init_state.
      await this.ensureCoreMLEncoder(modelName, uiFunctions);

      // Update the model path with the correct model
      this.modelPath = modelPath;
      this.setError(null);
      console.log(
        `Whisper.cpp plugin activated with model: ${modelName}, runOnAll: ${runOnAll}`,
      );

      // Warm-up is temporarily disabled to evaluate normal per-dictation model loading.
      // Keep the implementation available so the behavior can be restored easily.
    } catch (error) {
      this.setActive(false);
      throw error;
    }
  }

  async initialize(): Promise<void> {
    this.setLoadingState(true, "Initializing Whisper.cpp plugin...");

    try {
      // Only verify binary is available - don't check models here
      const available = await this.isBinaryAvailable();
      if (!available) {
        throw new Error("Whisper.cpp binary not found or not executable");
      }

      this.setInitialized(true);
      this.setLoadingState(false);
      console.log("Whisper.cpp plugin initialized successfully");
    } catch (error) {
      this.setError(`Whisper.cpp initialization failed: ${error}`);
      this.setLoadingState(false);
      throw error;
    }
  }

  async onDeactivate(): Promise<void> {
    this.setActive(false);
    this.stopWarmupLoop();
    await this.stopTranscription();
    // Aborting requests termination; only close releases the process queue.
    // Keep Electron alive so the five-second SIGKILL fallback can run.
    await this.whisperProcessQueue;
  }

  async listData(): Promise<
    Array<{ name: string; description: string; size: number; id: string }>
  > {
    const dataItems: Array<{
      name: string;
      description: string;
      size: number;
      id: string;
    }> = [];

    try {
      const modelsDir = this.config.getModelsDir();

      // List downloaded models
      if (existsSync(modelsDir)) {
        const files = readdirSync(modelsDir);
        for (const file of files) {
          const modelPath = join(modelsDir, file);
          try {
            if (file.endsWith(".bin")) {
              const stats = require("fs").statSync(modelPath);
              dataItems.push({
                name: file.replace(".bin", ""),
                description: `Whisper.cpp model file`,
                size: stats.size,
                id: `model:${file}`,
              });
            } else if (file.endsWith(".mlmodelc")) {
              const dirSize =
                FileSystemService.calculateDirectorySize(modelPath);
              dataItems.push({
                name: file,
                description: `Whisper.cpp CoreML model`,
                size: dirSize,
                id: `model:${file}`,
              });
            }
          } catch (error) {
            console.warn(`Failed to stat model file ${file}:`, error);
          }
        }
      }

      // List temp files
      if (existsSync(this.tempDir)) {
        const tempFiles = readdirSync(this.tempDir);
        for (const tempFile of tempFiles) {
          const tempPath = join(this.tempDir, tempFile);
          try {
            const stats = require("fs").statSync(tempPath);
            dataItems.push({
              name: tempFile,
              description: `Temporary audio file`,
              size: stats.size,
              id: `temp:${tempFile}`,
            });
          } catch (error) {
            console.warn(`Failed to stat temp file ${tempFile}:`, error);
          }
        }
      }

      // List secure storage keys
      const secureKeys = await this.listSecureKeys();
      for (const key of secureKeys) {
        dataItems.push({
          name: key,
          description: `Secure storage item`,
          size: 0,
          id: `secure:${key}`,
        });
      }
    } catch (error) {
      console.warn("Failed to list Whisper.cpp plugin data:", error);
    }

    return dataItems;
  }

  async deleteDataItem(id: string): Promise<void> {
    const [type, identifier] = id.split(":", 2);

    try {
      switch (type) {
        case "model":
          const modelPath = join(this.config.getModelsDir(), identifier);
          if (existsSync(modelPath)) {
            const stats = require("fs").statSync(modelPath);
            if (stats.isDirectory()) {
              FileSystemService.deleteDirectory(modelPath);
              console.log(`Deleted model directory: ${identifier}`);
            } else {
              require("fs").unlinkSync(modelPath);
              console.log(`Deleted model file: ${identifier}`);
            }
          }
          break;

        case "temp":
          const tempPath = join(this.tempDir, identifier);
          if (existsSync(tempPath)) {
            require("fs").unlinkSync(tempPath);
            console.log(`Deleted temp file: ${identifier}`);
          }
          break;

        case "secure":
          await this.deleteSecureValue(identifier);
          console.log(`Deleted secure data: ${identifier}`);
          break;

        default:
          throw new Error(`Unknown data type: ${type}`);
      }
    } catch (error) {
      console.error(`Failed to delete data item ${id}:`, error);
      throw error;
    }
  }

  async deleteAllData(): Promise<void> {
    try {
      // Clear temp files
      if (existsSync(this.tempDir)) {
        const tempFiles = readdirSync(this.tempDir);
        for (const file of tempFiles) {
          try {
            require("fs").unlinkSync(join(this.tempDir, file));
          } catch (error) {
            console.warn(`Failed to delete temp file ${file}:`, error);
          }
        }
      }

      // Clear secure storage
      await this.clearSecureData();

      // Clear downloaded models
      const modelsDir = this.config.getModelsDir();
      if (existsSync(modelsDir)) {
        const files = readdirSync(modelsDir);

        for (const file of files) {
          const filePath = join(modelsDir, file);

          try {
            const stats = require("fs").statSync(filePath);

            // Delete model files and Core ML models
            if (file.endsWith(".bin") || file.endsWith(".mlmodelc")) {
              if (stats.isDirectory()) {
                // Core ML models are directories
                FileSystemService.deleteDirectory(filePath);
              } else {
                require("fs").unlinkSync(filePath);
              }
              console.log(`Deleted Whisper model: ${file}`);
            }
          } catch (error) {
            console.warn(`Failed to delete model ${file}:`, error);
          }
        }
      }

      console.log("Whisper.cpp plugin: all data cleared");
    } catch (error) {
      console.error("Failed to clear all Whisper.cpp plugin data:", error);
      throw error;
    }
  }

  /** Switch only to an existing local model, without downloads or other option changes. */
  async selectDownloadedModel(modelName: string): Promise<void> {
    const models = this.getSchema().find((item) => item.key === "model")?.options || [];
    if (!models.some((model) => model.value === modelName)) {
      throw new Error(`Unknown Whisper model: ${modelName}`);
    }
    if (this.getState().isLoading || this.isCurrentlyTranscribing || this.isWarmupRunning) {
      throw new Error("Whisper is busy. Wait until processing, warm-up, or downloading finishes.");
    }
    const modelPath = join(this.config.getModelsDir(), modelName);
    const stats = existsSync(modelPath) ? statSync(modelPath) : null;
    if (!stats?.isFile() || stats.size === 0) {
      throw new Error(`Model ${modelName} is not downloaded. Download it in Settings first.`);
    }
    await this.ensureCoreMLEncoder(modelName);
    const supportedLanguages = this.getLanguageOptionsForModel(modelName);
    const currentLanguage = this.options.language || "auto";
    const nextLanguage = supportedLanguages.some((option) => option.value === currentLanguage)
      ? currentLanguage
      : supportedLanguages.find((option) => option.value === "en")?.value || "auto";
    // Validate everything before committing runtime values.
    if (modelName !== this.options.model) this.cancelPendingWork();
    this.options = { ...this.options, model: modelName, language: nextLanguage };
    this.modelPath = modelPath;
  }

  async updateOptions(
    options: Record<string, any>,
    uiFunctions?: PluginUIFunctions,
  ): Promise<void> {
    // Store previous model for change detection
    const previousModel = this.options.model;
    const previousModelPath = this.modelPath;
    if (options.model && options.model !== previousModel) this.cancelPendingWork();
    const previousRunOnAll = this.options.runOnAll;
    const nextOptions = { ...options };
    if (nextOptions.model) {
      const nextLanguage = nextOptions.language || this.options.language || "auto";
      const supportedLanguages = this.getLanguageOptionsForModel(nextOptions.model);
      if (!supportedLanguages.some((option) => option.value === nextLanguage)) {
        nextOptions.language = supportedLanguages.find((option) => option.value === "en")?.value || "auto";
      }
    }
    this.setOptions(nextOptions);

    // Handle runOnAll setting changes
    if (
      options.runOnAll !== undefined &&
      options.runOnAll !== previousRunOnAll
    ) {
      const runOnAll = options.runOnAll;
      this.setActivationCriteria({
        runOnAll,
        skipTransformation: false,
      });
      console.log(`Whisper.cpp plugin runOnAll updated to: ${runOnAll}`);

      // The plugin manager needs to be notified to update buffering state
      // This happens automatically when the plugin manager checks getActivationCriteria
    }

    // Handle Core ML setting changes
    if (
      options.useCoreML !== undefined &&
      options.useCoreML !== this.useCoreML
    ) {
      const modelName = this.options.model || "ggml-base.en.bin";

      if (options.useCoreML) {
        if (uiFunctions) {
          uiFunctions.showProgress(
            `Downloading Core ML model for ${modelName}...`,
            0,
          );
        }
        this.setLoadingState(
          true,
          `Downloading Core ML model for ${modelName}...`,
        );

        try {
          const coreMLPath = await this.downloadCoreMLModel(modelName);
          if (coreMLPath) {
            this.useCoreML = true;
            this.options.useCoreML = true;
            this.resolvedBinaryPath = this.getBinaryPath();
            this.setLoadingState(false);

            if (uiFunctions) {
              uiFunctions.showSuccess(`Core ML model downloaded successfully`);
              uiFunctions.hideProgress();
            }
          } else {
            throw new Error("Failed to download Core ML model");
          }
        } catch (error) {
          const errorMsg = `Failed to download Core ML model: ${error}`;
          // updateOptions() stages incoming options before processing them. If
          // the encoder cannot be prepared, roll back the runtime setting so
          // the app does not report Core ML as enabled without its asset.
          this.useCoreML = false;
          this.options.useCoreML = false;
          this.resolvedBinaryPath = this.getBinaryPath();
          this.setError(errorMsg);
          this.setLoadingState(false);
          if (uiFunctions) {
            uiFunctions.showError(errorMsg);
            uiFunctions.hideProgress();
          }
          throw new Error(errorMsg);
        }
      } else {
        if (uiFunctions) {
          uiFunctions.showProgress("Removing Core ML models...", 0);
        }
        this.setLoadingState(true, "Removing Core ML models...");

        try {
          await this.deleteCoreMLModels();
          this.useCoreML = false;
          this.options.useCoreML = false;
          this.resolvedBinaryPath = this.getBinaryPath();
          this.setLoadingState(false);

          if (uiFunctions) {
            uiFunctions.showSuccess("Core ML models removed successfully");
            uiFunctions.hideProgress();
          }
        } catch (error) {
          const errorMsg = `Failed to remove Core ML models: ${error}`;
          this.setError(errorMsg);
          this.setLoadingState(false);
          if (uiFunctions) {
            uiFunctions.showError(errorMsg);
            uiFunctions.hideProgress();
          }
        }
      }
    }

    // Handle model changes only when a new model is selected
    if (options.model && options.model !== previousModel) {
      if (uiFunctions) {
        uiFunctions.showProgress(`Switching to model ${options.model}...`, 0);
      }
      this.setLoadingState(true, `Switching to model ${options.model}...`);

      try {
        const modelPath = join(this.config.getModelsDir(), options.model);

        if (!existsSync(modelPath)) {
          const message = `Model ${options.model} not found, downloading...`;
          this.setLoadingState(true, message);
          if (uiFunctions) {
            uiFunctions.showProgress(message, 0);
          }

          await this.downloadModel(options.model, uiFunctions);

          await this.ensureCoreMLEncoder(options.model, uiFunctions);

          if (existsSync(modelPath)) {
            this.modelPath = modelPath;
            this.setLoadingState(false);
            if (uiFunctions) {
              uiFunctions.showSuccess(
                `Downloaded and switched to model ${options.model}`,
              );
              uiFunctions.hideProgress();
            }
          } else {
            throw new Error(`Failed to download model ${options.model}`);
          }
        } else {
          await this.ensureCoreMLEncoder(options.model, uiFunctions);
          this.modelPath = modelPath;
          this.setLoadingState(false);
          if (uiFunctions) {
            uiFunctions.showSuccess(`Switched to model ${options.model}`);
            uiFunctions.hideProgress();
          }
        }
      } catch (error) {
        const errorMsg = `Failed to switch model: ${error}`;
        this.options.model = previousModel;
        this.modelPath = previousModelPath;
        this.setError(errorMsg);
        this.setLoadingState(false);
        if (uiFunctions) {
          uiFunctions.showError(errorMsg);
          uiFunctions.hideProgress();
        }
        throw new Error(errorMsg);
      }
    }

    // All configuration is now handled via options
    console.log("Whisper.cpp plugin options updated:", options);
  }

  onDictationWindowShow(): void {
    this.isWindowVisible = true;
  }

  onDictationWindowHide(): void {
    this.isWindowVisible = false;
  }

  private startWarmupLoop() {
    if (this.warmupTimer) return;
    this.warmupTimer = setInterval(() => {
      this.runWarmupIfIdle();
    }, 5000);
  }

  private stopWarmupLoop() {
    if (this.warmupTimer) {
      clearInterval(this.warmupTimer);
      this.warmupTimer = null;
    }
  }

  private async runWarmupIfIdle() {
    if (this.isWarmupRunning) return; // Don't start another warmup if one is already running
    if (!this.isPluginActive()) return;
    if (this.isCurrentlyTranscribing) return;
    if (this.isRunning) return;
    if (this.isWindowVisible) return; // Don't run warmup during active dictation
    if (this.warmupFailedModel === this.modelPath) return;

    const controller = new AbortController();
    this.warmupController = controller;
    const modelPath = this.modelPath;
    this.isWarmupRunning = true;
    this.emit("warmup-state-changed", true);
    let tempAudioPath: string | null = null;
    try {
      // Warmup: Running dummy audio (log removed for production)

      // Run a tiny silent segment to keep binary/model hot
      // Bypass transcription state management and call whisper.cpp directly
      const dummy = new Float32Array(16000);
      tempAudioPath = await this.saveAudioAsWav(dummy);

      try {
        await this.transcribeWithWhisperCpp(tempAudioPath, WhisperCppTranscriptionPlugin.EXTENDED_TRANSCRIPTION_TIMEOUT_MS, controller.signal);
      } catch (e) {
        if (!controller.signal.aborted) {
          this.warmupFailedModel = modelPath;
          console.warn("Whisper.cpp warmup transcription failed:", e);
        }
      }
    } catch (e) {
      console.warn("Whisper.cpp warmup failed:", e);
    } finally {
      if (tempAudioPath !== null) {
        // Clean up temp file
        try {
          unlinkSync(tempAudioPath);
        } catch (err) {
          console.warn("Failed to delete warmup audio file:", err);
        }
      }
      this.isWarmupRunning = false;
      this.warmupController = null;
      this.emit("warmup-state-changed", false);
    }
  }

  /**
   * Ensure model is available for onboarding/setup
   */
  public async ensureModelAvailable(
    options: Record<string, any>,
    onProgress?: (progress: any) => void,
    onLog?: (line: string) => void,
    abortSignal?: AbortSignal,
  ): Promise<boolean> {
    // Check if already aborted
    if (abortSignal?.aborted) {
      const error = new Error("Download aborted");
      error.name = "AbortError";
      throw error;
    }

    const modelName =
      options.model ||
      this.getSchema().find((opt) => opt.key === "model")?.default ||
      "ggml-base.en.bin";
    onLog?.(`Ensuring Whisper.cpp model ${modelName} is available`);

    const modelPath = join(this.config.getModelsDir(), modelName);
    if (existsSync(modelPath)) {
      this.modelPath = modelPath;
      onLog?.(`Whisper.cpp model ${modelName} already available`);
      return true;
    }

    try {
      await this.downloadModel(
        modelName,
        {
          showProgress: (message: string, progress: number) => {
            onProgress?.({
              message,
              percent: progress,
              status: progress >= 100 ? "complete" : "downloading",
            });
          },
          showDownloadProgress: (downloadProgress: any) => {
            onProgress?.(downloadProgress);
          },
          hideProgress: () => {
            // No-op: Progress hiding handled by caller
          },
          showError: (error: string) => {
            onLog?.(`Error: ${error}`);
          },
          showSuccess: (message: string) => {
            onLog?.(message);
          },
          confirmAction: async (message: string) => true,
        },
        abortSignal,
      );
      return true;
    } catch (error: any) {
      onLog?.(`Failed to download model ${modelName}: ${error.message}`);
      throw error;
    }
  }

  async downloadModel(
    modelName: string,
    uiFunctions?: PluginUIFunctions,
    abortSignal?: AbortSignal,
  ): Promise<void> {
    this.setLoadingState(true, `Downloading ${modelName}...`);

    try {
      const downloadProgress = {
        status: "downloading" as const,
        progress: 0,
        message: `Starting download of ${modelName}...`,
        modelName,
      };

      this.setDownloadProgress(downloadProgress);
      if (uiFunctions) {
        uiFunctions.showDownloadProgress(downloadProgress);
      }

      // Download the main GGML model first
      const modelPath = join(this.config.getModelsDir(), modelName);
      const ggmlUrl = `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/${modelName}`;

      if (!existsSync(modelPath)) {
        if (uiFunctions) {
          uiFunctions.showProgress(`Downloading ${modelName}...`, 10);
        }

        await this.downloadFileWithProgress(
          ggmlUrl,
          modelPath,
          modelName,
          (progress) => {
            const adjustedProgress = Math.min(Math.round(progress * 0.5), 50); // Use first 50% for main model
            uiFunctions?.showProgress(
              `Downloading ${modelName}... ${adjustedProgress}%`,
              adjustedProgress,
            );
            this.setDownloadProgress({
              status: "downloading",
              progress: adjustedProgress,
              message: `Downloading ${modelName}... ${adjustedProgress}%`,
              modelName,
            });
          },
          abortSignal,
        );

        if (uiFunctions) {
          uiFunctions.showProgress(`${modelName} downloaded successfully`, 50);
        }
      } else {
        if (uiFunctions) {
          uiFunctions.showProgress(`${modelName} already exists`, 50);
        }
      }

      // Download the companion encoder only when the Core ML binary is active.
      // The regular whisper-cli build can still use Metal without this asset.
      if (this.isAppleSilicon && this.useCoreML) {
        if (uiFunctions) {
          uiFunctions.showProgress(
            `Downloading Core ML model for ${modelName}...`,
            60,
          );
        }

        try {
          const coreMLPath = await this.downloadCoreMLModel(modelName);
          if (coreMLPath) {
            console.log(`Core ML model downloaded: ${coreMLPath}`);
            if (uiFunctions) {
              uiFunctions.showProgress(
                `Core ML model downloaded successfully`,
                90,
              );
            }
          } else {
            throw new Error(`Core ML encoder for ${modelName} is unavailable`);
          }
        } catch (error) {
          console.warn(`Core ML model download error: ${error}`);
          if (uiFunctions) {
            uiFunctions.showProgress(
              `Core ML encoder download failed`,
              90,
            );
          }
          // Do not mark a Core ML-enabled model download as successful without
          // the matching encoder. The non-Core-ML binary does not need it.
          throw error;
        }
      }

      // Update model path after successful download
      this.modelPath = join(this.config.getModelsDir(), modelName);

      const finalProgress = {
        status: "complete" as const,
        progress: 100,
        message: `${modelName} download complete`,
        modelName,
      };

      this.setDownloadProgress(finalProgress);
      this.setLoadingState(false);

      if (uiFunctions) {
        uiFunctions.showProgress(`${modelName} ready`, 100);
        uiFunctions.hideProgress();
      }
    } catch (error) {
      const errorMsg = `Failed to download ${modelName}: ${error}`;
      this.setError(errorMsg);
      this.setLoadingState(false);
      if (uiFunctions) {
        uiFunctions.showError(errorMsg);
        uiFunctions.hideProgress();
      }
      throw error;
    }
  }

  /**
   * Delete all Core ML models
   */
  private async deleteCoreMLModels(): Promise<void> {
    if (!this.isAppleSilicon) {
      return;
    }

    try {
      const { readdirSync, unlinkSync, rmdirSync } = require("fs");
      const modelsDir = this.config.getModelsDir();
      const files = readdirSync(modelsDir);

      for (const file of files) {
        if (file.endsWith(".mlmodelc")) {
          const modelPath = join(modelsDir, file);
          try {
            // Remove the .mlmodelc directory
            const { rmSync } = require("fs");
            rmSync(modelPath, { recursive: true, force: true });
            console.log(`Deleted Core ML model: ${file}`);
          } catch (err) {
            console.warn(`Failed to delete Core ML model ${file}:`, err);
          }
        }
      }
    } catch (error) {
      console.warn("Failed to delete Core ML models:", error);
      throw error;
    }
  }
}
