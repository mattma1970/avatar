/**
 * Procedural blink scheduler — shared by all avatar renderers.
 *
 * Blinks are added on top of whatever the face source sends (A2F included):
 * dead eyes are the #1 uncanny trigger, and not every source drives eyelids.
 * Returns a blink weight in [0,1] (1 = fully closed) each update.
 */
export class BlinkScheduler {
  private nextIn = 1.5 + Math.random() * 3;
  private t = -1;
  private readonly duration = 0.13; // seconds for a full close-open cycle

  update(dt: number): number {
    if (this.t >= 0) {
      this.t += dt;
      const p = this.t / this.duration;
      if (p >= 1) {
        this.t = -1;
        this.nextIn = 1.8 + Math.random() * 3.8;
        return 0;
      }
      // fast close, slower open (triangle-ish)
      return p < 0.45 ? p / 0.45 : 1 - (p - 0.45) / 0.55;
    }
    this.nextIn -= dt;
    if (this.nextIn <= 0) {
      this.t = 0;
      return 0;
    }
    return 0;
  }
}
