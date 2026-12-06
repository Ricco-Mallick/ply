// Types for the vendored js-aruco2 (aruco.js): only what anchorLock.ts uses.
export declare const AR: { Detector: new (config: { dictionaryName: string }) => { detect(img: { width: number; height: number; data: Uint8ClampedArray }): { id: number; corners: { x: number; y: number }[] }[] } };
export declare const CV: unknown;
