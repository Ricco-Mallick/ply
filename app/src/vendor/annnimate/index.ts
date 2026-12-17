import { useLayoutEffect, type RefObject } from 'react';
import { init as init3dCardFlip } from './3d-card-flip';
import { init as initBackgroundFillButton } from './background-fill-button';
import { init as initCharacterAppear } from './character-appear';
import { init as initCinematicText } from './cinematic-text';
import { init as initCircleFillButton } from './circle-fill-button';
import { init as initCircleTransition } from './circle-transition';
import { init as initCounter } from './counter';
import { init as initCurveFillButton } from './curve-fill-button';
import { init as initCustomCursor } from './custom-cursor';
import { init as initDetailDrawer } from './detail-drawer';
import { init as initDualScramble } from './dual-scramble';
import { init as initElasticDivider } from './elastic-divider';
import { init as initElementReveal } from './element-reveal';
import { init as initFeatureDialog } from './feature-dialog';
import { init as initGooeyToast } from './gooey-toast';
import { init as initGradientFooter } from './gradient-footer';
import { init as initHideHeader } from './hide-header';
import { init as initHoverableList } from './hoverable-list';
import { init as initIconButton } from './icon-button';
import { init as initMagneticButton } from './magnetic-button';
import { init as initMorphingTabs } from './morphing-tabs';
import { init as initMultiStepForm } from './multi-step-form';
import { init as initProcessList } from './process-list';
import { init as initRisingCards } from './rising-cards';
import { init as initSvgDrawPath } from './svg-draw-path';
import { init as initTextReveal } from './text-reveal';
import { init as initTextScramble } from './text-scramble';
import { init as initTextShimmerWave } from './text-shimmer-wave';
import { init as initTextUnderline } from './text-underline';
import { init as initTooltip } from './tooltip';

const components = [
  init3dCardFlip,
  initBackgroundFillButton,
  initCharacterAppear,
  initCinematicText,
  initCircleFillButton,
  initCircleTransition,
  initCounter,
  initCurveFillButton,
  initCustomCursor,
  initDetailDrawer,
  initDualScramble,
  initElasticDivider,
  initElementReveal,
  initFeatureDialog,
  initGooeyToast,
  initGradientFooter,
  initHideHeader,
  initHoverableList,
  initIconButton,
  initMagneticButton,
  initMorphingTabs,
  initMultiStepForm,
  initProcessList,
  initRisingCards,
  initSvgDrawPath,
  initTextReveal,
  initTextScramble,
  initTextShimmerWave,
  initTextUnderline,
  initTooltip,
];

export function initAll(root: ParentNode = document): () => void {
  const stops = components.map(init => init(root));
  return () => stops.reverse().forEach(stop => stop());
}

export function useAnnnimate(ref: RefObject<ParentNode | null> | null, key?: unknown) {
  useLayoutEffect(() => ref?.current ? initAll(ref.current) : undefined, [ref,key]);
}

// React 19 callback ref for keyed nodes and conditional fragments.
export function annnimateRef(node: HTMLElement | null) {
  if (node) return initAll(node);
}
