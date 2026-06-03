import http from 'k6/http';
import { check } from 'k6';

// Constant arrival rate to find the throttling knee and the p99 at a
// sustainable request rate (set via RATE env).
const RATE = Number(__ENV.RATE || 500);

export const options = {
  scenarios: {
    fixed: {
      executor: 'constant-arrival-rate',
      rate: RATE,
      timeUnit: '1s',
      duration: '12s',
      preAllocatedVUs: 200,
      maxVUs: 800,
    },
  },
};

const TARGET = __ENV.TARGET || 'http://lb:9999';
const payload = JSON.stringify({
  id: 'tx-1329056812',
  transaction: { amount: 41.12, installments: 2, requested_at: '2026-03-11T18:45:53Z' },
  customer: { avg_amount: 82.24, tx_count_24h: 3, known_merchants: ['MERC-003', 'MERC-016'] },
  merchant: { id: 'MERC-016', mcc: '5411', avg_amount: 60.25 },
  terminal: { is_online: false, card_present: true, km_from_home: 29.23 },
  last_transaction: null,
});
const params = { headers: { 'Content-Type': 'application/json' } };

export default function () {
  const res = http.post(`${TARGET}/fraud-score`, payload, params);
  check(res, { '200': (r) => r.status === 200 });
}
