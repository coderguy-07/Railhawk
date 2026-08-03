/**
 * k6 load test — fraud scoring API latency SLA.
 *
 * Scenarios:
 *   sustained: 100 VUs × 2 min → p(95) < 100ms, error rate < 0.1%
 *   spike:     ramp 0→500 VUs over 30s → verify no 5xx cascade
 *
 * Run:
 *   k6 run tests/load/fraud_scoring.js \
 *     -e BASE_URL=http://localhost:8000 \
 *     -e API_KEY=dev_key_1
 *
 * Prerequisites:
 *   docker-compose up -d && API_BASE_URL=http://localhost:8000 curl /health/ready
 */

import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate, Trend } from 'k6/metrics';

// ── Custom metrics ───────────────────────────────────────────────────────────

const errorRate = new Rate('fraud_score_errors');
const scoreLatency = new Trend('fraud_score_latency', true);
const blockRate = new Rate('fraud_score_blocks');

// ── Thresholds ───────────────────────────────────────────────────────────────

export const options = {
  scenarios: {
    sustained: {
      executor: 'constant-vus',
      vus: 100,
      duration: '2m',
      tags: { scenario: 'sustained' },
    },
    spike: {
      executor: 'ramping-vus',
      startVUs: 0,
      stages: [
        { duration: '30s', target: 500 }, // ramp up to 500 VUs
        { duration: '30s', target: 500 }, // hold at 500
        { duration: '30s', target: 0 },   // ramp down
      ],
      startTime: '2m30s', // start after sustained scenario
      tags: { scenario: 'spike' },
    },
  },
  thresholds: {
    // Sustained scenario: P95 < 100ms, error rate < 0.1%
    'http_req_duration{scenario:sustained}': ['p(95)<100'],
    'fraud_score_errors{scenario:sustained}': ['rate<0.001'],

    // Spike scenario: no hard latency SLA, but no 5xx cascade allowed
    'http_req_failed{scenario:spike}': ['rate<0.05'], // < 5% error during spike is acceptable
  },
};

// ── Payload factory ──────────────────────────────────────────────────────────

function generateUpiPayload() {
  const txnId = `load_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  return JSON.stringify({
    transaction_id: txnId,
    timestamp_utc: new Date().toISOString(),
    rail: 'upi',
    channel: 'upi_push',
    amount_inr: (Math.random() * 49900 + 100).toFixed(2), // ₹100–₹50,000
    currency_code: 'INR',
    customer_id_hash: 'a'.repeat(64), // deterministic 64-char hash
    merchant_country: 'IN',
    vpa_sender_hash: 'b'.repeat(64),
    data_source: 'synthetic',
  });
}

// ── VU script ────────────────────────────────────────────────────────────────

export default function () {
  const baseUrl = __ENV.BASE_URL || 'http://localhost:8000';
  const apiKey = __ENV.API_KEY || 'dev_key_1';

  const headers = {
    'Content-Type': 'application/json',
    'Authorization': `Bearer ${apiKey}`,
  };

  const res = http.post(`${baseUrl}/v1/transaction/score`, generateUpiPayload(), { headers });

  // Track custom metrics
  const ok = check(res, {
    'status is 200': (r) => r.status === 200,
    'has decision field': (r) => {
      try {
        const body = JSON.parse(r.body);
        return ['ALLOW', 'REVIEW', 'BLOCK'].includes(body.decision);
      } catch {
        return false;
      }
    },
    'latency_ms present': (r) => {
      try {
        return typeof JSON.parse(r.body).latency_ms === 'number';
      } catch {
        return false;
      }
    },
  });

  errorRate.add(!ok);
  scoreLatency.add(res.timings.duration);

  if (res.status === 200) {
    try {
      const body = JSON.parse(res.body);
      blockRate.add(body.decision === 'BLOCK');
    } catch {
      // ignore parse errors — already tracked via errorRate
    }
  }

  // Minimal think time — represents async mobile app request pacing
  sleep(0.01);
}

// ── Teardown summary ─────────────────────────────────────────────────────────

export function handleSummary(data) {
  const p95 = data.metrics['http_req_duration']
    ? data.metrics['http_req_duration'].values['p(95)']
    : null;
  const errRate = data.metrics['fraud_score_errors']
    ? data.metrics['fraud_score_errors'].values.rate
    : null;

  console.log('');
  console.log('=== Fraud Scoring Load Test Summary ===');
  console.log(`  P95 latency : ${p95 !== null ? p95.toFixed(1) + 'ms' : 'N/A'} (SLA: <100ms)`);
  console.log(`  Error rate  : ${errRate !== null ? (errRate * 100).toFixed(3) + '%' : 'N/A'} (SLA: <0.1%)`);
  console.log('');

  return {
    stdout: JSON.stringify(data, null, 2),
  };
}
