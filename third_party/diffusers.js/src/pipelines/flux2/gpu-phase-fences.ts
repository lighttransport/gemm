// Measure time between consecutive GPU queue completions without blocking
// generation. Mark once before the phase and again after submitting its work.

interface GpuPhaseFenceRuntime {
  /** Resolves when all work submitted so far has completed. */
  queueIdle(): Promise<void>;
}

interface GpuPhaseFences {
  mark(onDone: (phaseMs: number) => void): void;
}

export function makeGpuPhaseFences(rt: GpuPhaseFenceRuntime): GpuPhaseFences {
  let prevDone = performance.now();
  return {
    mark(onDone: (phaseMs: number) => void): void {
      const submitted = performance.now();
      void rt.queueIdle().then(() => {
        const done = performance.now();
        // Serial queue: this phase started when the previous phase's work finished (or at
        // submission, if the queue had drained and the GPU was idle in between).
        const phaseMs = done - Math.max(prevDone, submitted);
        prevDone = done;
        onDone(phaseMs);
      }).catch(() => { /* device torn down mid-generation — nothing to report */ });
    },
  };
}
