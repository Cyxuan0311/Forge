<script setup lang="ts">
/**
 * MessageItem - one chat turn.
 *
 * Assistant output is rendered straight onto the page: no bubble, no border,
 * no role label -- just the markdown, the way the model wrote it. The user turn
 * keeps a filled bubble so the two sides stay distinguishable at a glance.
 *
 * The body comes from renderMd(), which HTML-escapes every input fragment
 * before adding any markup, so v-html here is safe against model output (and
 * pasted user input) containing HTML.
 */
import { computed, ref } from 'vue'
import { renderMd } from '../markdown'
import { activeConv, copyText, deleteMessage, regenerate, store } from '../store'
import ThinkingIndicator from './ThinkingIndicator.vue'
import { Icon } from '../icons'
import type { ChatMessage, MessageStats } from '../types'

const props = defineProps<{ message: ChatMessage }>()

const copied = ref(false)
const canRegenerate = computed(() => props.message.role !== 'user')
const body = computed(() => renderMd(props.message.text || ''))

// ---- token usage popover ----
/** Popover visibility; hover keeps it open, touch taps it. */
const showTok = ref(false)
let tokTimer = 0

function tokEnter(): void {
  window.clearTimeout(tokTimer)
  showTok.value = true
}

function tokLeave(): void {
  window.clearTimeout(tokTimer)
  tokTimer = window.setTimeout(() => (showTok.value = false), 120)
}

/** One labelled row of the popover. */
interface TokRow {
  label: string
  value: string
}

interface TokGroup {
  title: string
  rows: TokRow[]
}

/**
 * Token + performance breakdown for this turn, grouped for the popover.
 *
 * Token counts and prefill/decode timings come from the server's `usage`;
 * TTFT and the round trip are client-measured. The reasoning/answer split is
 * NOT reported by the server, so it is estimated from each part's share of the
 * output characters and explicitly labelled as such.
 */
const tokenGroups = computed<TokGroup[]>(() => {
  const s: MessageStats | undefined = props.message.stats
  if (!s) return []
  const fmt = (v: number) => (v >= 1000 ? v.toLocaleString('en-US') : String(v))
  const ms = (v: number) =>
    v >= 1000 ? (v / 1000).toFixed(2) + ' s' : Math.round(v) + ' ms'
  const groups: TokGroup[] = []

  if (s.prompt_tokens !== undefined || s.completion_tokens !== undefined) {
    const rows: TokRow[] = []
    if (s.prompt_tokens !== undefined) rows.push({ label: 'Input', value: fmt(s.prompt_tokens) })
    if (s.completion_tokens !== undefined)
      rows.push({ label: 'Output', value: fmt(s.completion_tokens) })
    if (s.prompt_tokens !== undefined && s.completion_tokens !== undefined)
      rows.push({ label: 'Total', value: fmt(s.prompt_tokens + s.completion_tokens) })
    const reasoning = props.message.reasoning ?? ''
    const text = props.message.text ?? ''
    if (s.completion_tokens !== undefined && reasoning) {
      const chars = reasoning.length + text.length
      if (chars > 0) {
        const rTok = Math.round((s.completion_tokens * reasoning.length) / chars)
        rows.push({ label: 'Reasoning (est.)', value: fmt(rTok) })
        rows.push({ label: 'Answer (est.)', value: fmt(s.completion_tokens - rTok) })
      }
    }
    if (rows.length) groups.push({ title: 'Tokens', rows })
  }

  const perf: TokRow[] = []
  if (s.prefill_ms !== undefined && s.prefill_ms > 0) {
    perf.push({ label: 'Prefill', value: ms(s.prefill_ms) })
    if (s.prompt_tokens !== undefined && s.prompt_tokens > 0)
      perf.push({
        label: 'Prefill speed',
        value: ((s.prompt_tokens / s.prefill_ms) * 1000).toFixed(1) + ' tok/s',
      })
  }
  if (s.decode_ms !== undefined && s.decode_ms > 0)
    perf.push({ label: 'Decode', value: ms(s.decode_ms) })
  if (s.ttft_ms !== undefined)
    perf.push({ label: 'Time to first token', value: ms(s.ttft_ms) })
  if (s.tokens_per_sec !== undefined && s.tokens_per_sec > 0)
    perf.push({ label: 'Generation speed', value: s.tokens_per_sec.toFixed(1) + ' tok/s' })
  if (
    s.decode_ms !== undefined &&
    s.decode_ms > 0 &&
    s.completion_tokens !== undefined &&
    s.completion_tokens > 0
  )
    perf.push({
      label: 'Latency per token',
      value: (s.decode_ms / s.completion_tokens).toFixed(1) + ' ms',
    })
  if (s.wall_ms !== undefined) perf.push({ label: 'Round trip', value: ms(s.wall_ms) })
  if (perf.length) groups.push({ title: 'Performance', rows: perf })
  return groups
})

/**
 * True only for the message currently being written into. `store.streaming`
 * alone is not enough: every earlier assistant turn that has no visible text
 * (for example one that only ran tools before the answer) would light up as
 * well, so sending a new prompt replayed the thinking animation across the
 * whole thread. The live message is always the last one in the active
 * conversation, because streamCompletion() appends into that slot.
 */
const isStreaming = computed(() => {
  if (!store.streaming || props.message.role === 'user') return false
  const conv = activeConv.value
  if (!conv || conv.id !== store.activeId) return false
  return conv.messages[conv.messages.length - 1]?.id === props.message.id
})
/** Reasoning has started but no visible content yet -> "Thinking". */
const thinkingMode = computed<'waiting' | 'thinking' | 'writing'>(() => {
  if (!isStreaming.value) return 'waiting'
  return props.message.reasoning ? 'thinking' : 'waiting'
})

/**
 * The per-turn perf line. Server numbers (tokens, prefill, decode, tok/s) are
 * preferred; the client's own TTFT and wall clock fill in whatever the server
 * did not report, so the line is never half-empty.
 */
const perfBits = computed<string[]>(() => {
  const s: MessageStats | undefined = props.message.stats
  if (!s) return []
  const bits: string[] = []
  const ms = (v: number) => (v >= 1000 ? (v / 1000).toFixed(2) + 's' : Math.round(v) + 'ms')
  if (s.tokens_per_sec !== undefined && s.tokens_per_sec > 0)
    bits.push(s.tokens_per_sec.toFixed(1) + ' tok/s')
  if (s.prefill_ms !== undefined && s.prefill_ms > 0) bits.push('prefill ' + ms(s.prefill_ms))
  if (s.decode_ms !== undefined && s.decode_ms > 0) bits.push('decode ' + ms(s.decode_ms))
  if (s.ttft_ms !== undefined) bits.push('ttft ' + ms(s.ttft_ms))
  if (s.prompt_tokens !== undefined && s.completion_tokens !== undefined)
    bits.push(s.prompt_tokens + ' → ' + s.completion_tokens + ' tok')
  else if (s.completion_tokens !== undefined) bits.push(s.completion_tokens + ' tok')
  if (s.wall_ms !== undefined) bits.push('total ' + ms(s.wall_ms))
  return bits
})

async function copy(msg: string, done: () => void): Promise<void> {
  if (await copyText(msg)) {
    done()
  }
}

async function onCopy(): Promise<void> {
  if (!props.message.text) return
  await copy(props.message.text, () => {
    copied.value = true
    window.setTimeout(() => (copied.value = false), 1400)
  })
}

function onDelete(): void {
  if (activeConv.value) deleteMessage(activeConv.value.id, props.message.id)
}

function onRegenerate(): void {
  void regenerate(props.message.id)
}

/**
 * Code-block copy, wired by delegation because the blocks come from v-html.
 * The text is read straight off the DOM rather than smuggled through a data
 * attribute: nothing the model wrote ever has to survive a round trip through
 * an attribute to be recovered.
 */
async function onBodyClick(e: MouseEvent): Promise<void> {
  const btn = (e.target as HTMLElement).closest('.code-copy') as HTMLElement | null
  if (!btn) return
  const code = btn.closest('.codeblock')?.querySelector('code')?.textContent ?? ''
  const label = btn.textContent
  await copy(code, () => {
    btn.textContent = 'Copied'
    window.setTimeout(() => (btn.textContent = label), 1400)
  })
}
</script>

<template>
  <div class="msg" :class="message.role">
    <div class="content">
      <details v-if="message.reasoning" class="reasoning">
        <summary>Thinking</summary>
        <div>{{ message.reasoning }}</div>
      </details>
      <div v-if="message.tools && message.tools.length" class="toolruns">
        <details
          v-for="(t, i) in message.tools"
          :key="t.id || i"
          class="toolrun"
          :class="t.status"
          :open="t.status === 'running' || t.status === 'error'"
        >
          <summary>
            <span class="toolrun-name">{{ t.name }}</span>
            <span class="toolrun-state">
              {{ t.status === 'running' ? 'running…' : t.status === 'ok' ? 'done' : 'failed' }}
              <span v-if="t.ms !== undefined" class="toolrun-ms">{{ Math.round(t.ms) }} ms</span>
            </span>
          </summary>
          <div class="toolrun-body">
            <pre v-if="t.args" class="toolrun-args">{{ t.args }}</pre>
            <pre v-if="t.status === 'error'" class="toolrun-out err">{{ t.error }}</pre>
            <pre v-else-if="t.result" class="toolrun-out">{{ t.result }}</pre>
          </div>
        </details>
      </div>
      <ThinkingIndicator v-if="isStreaming && !message.text" :mode="thinkingMode" />
      <div class="body" v-html="body" @click="onBodyClick" />
      <div v-if="message.images && message.images.length" class="imgs">
        <img v-for="im in message.images" :key="im.name" :src="im.dataUrl" :alt="im.name" />
      </div>
      <div v-if="message.files && message.files.length" class="filechips">
        <span v-for="f in message.files" :key="f.name" class="chip">{{ f.name }}</span>
      </div>
      <div v-if="perfBits.length" class="perf">
        <span v-for="b in perfBits" :key="b" class="perf-bit">{{ b }}</span>
      </div>
      <div v-if="message.text" class="actions">
        <button
          class="act"
          :class="{ done: copied }"
          :title="copied ? 'Copied' : 'Copy message'"
          @click="onCopy"
        >
          <Icon :name="copied ? 'check' : 'copy'" :size="16" />
        </button>
        <div
          v-if="tokenGroups.length"
          class="tokwrap"
          @mouseenter="tokEnter"
          @mouseleave="tokLeave"
        >
          <button
            class="act"
            :class="{ on: showTok }"
            title="Token usage"
            :aria-expanded="showTok"
            @click="showTok = !showTok"
          >
            <Icon name="gauge" :size="16" />
          </button>
          <div
            v-if="showTok"
            class="tokpop"
            role="tooltip"
            @mouseenter="tokEnter"
            @mouseleave="tokLeave"
          >
            <div class="tokpop-title">Token usage</div>
            <div v-for="g in tokenGroups" :key="g.title" class="tokpop-group">
              <div class="tokpop-group-title">{{ g.title }}</div>
              <div v-for="r in g.rows" :key="r.label" class="tokpop-row">
                <span class="tokpop-label">{{ r.label }}</span>
                <span class="tokpop-value">{{ r.value }}</span>
              </div>
            </div>
          </div>
        </div>
        <button
          v-if="canRegenerate"
          class="act"
          title="Run this turn again"
          :disabled="store.streaming"
          @click="onRegenerate"
        >
          <Icon name="retry" :size="16" />
        </button>
        <button class="act danger" title="Delete message" @click="onDelete">
          <Icon name="trash" :size="16" />
        </button>
      </div>
    </div>
  </div>
</template>
