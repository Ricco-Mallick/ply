// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import { initAll } from '../vendor/annnimate';
import { init as cursor } from '../vendor/annnimate/custom-cursor';
import { init as transition } from '../vendor/annnimate/circle-transition';

// React owns its mounted subtrees. Library initializes after rendering its templates.
const page = document.body.dataset.motion;
const stops = ['tutorial','model'].includes(page ?? '') ? [initAll()] : [cursor(),transition()];
if (import.meta.hot) import.meta.hot.dispose(() => stops.forEach(stop => stop()));
