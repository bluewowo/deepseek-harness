import { describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { CallId, createUserMessage, type StreamChunk } from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import AgentRegistry, { type Agent } from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import { MockAdapter } from './mock-adapter.ts'

/**
 * Regression: max-token truncation + adapter replay state must not poison the session.
 *
 * `BlockAssembler.blocks()` drops tool calls on a `max-tokens` finish because a
 * truncated tool call cannot be executed safely. The pi-ai adapter, however,
 * projects the FULL response (truncated tool call included) into
 * `finish.replayState`. If the agent loop persists both, the stored assistant
 * message's `content` and `source.replayState` disagree in block count — and
 * every later replay of that session throws `INVALID_REPLAY_STATE`
 * (llm-pi-ai `replayedAssistant`: "block count does not match assistant
 * content"), bricking the session and every fork of it.
 *
 * Fix under test: when the finish reason is `max-tokens`, the loop must not
 * record the adapter replay state (the truncated stream is not a complete
 * response and must replay as foreign history).
 */

async function harness(adapter: MockAdapter) {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(SessionStore)
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(AgentRegistry)
  await ctx.plugin(AgentLoop, { agents: [] })
  ctx.llm.registerAdapter(['mock'], adapter)
  return ctx
}

function waitForIdle(ctx: Context, agent: Agent): Promise<void> {
  return new Promise((resolve) => {
    const dispose = ctx.on('agent/status', ({ agent: subject, status }) => {
      if (subject === agent && status === 'idle') {
        dispose()
        resolve()
      }
    })
  })
}

function send(agent: Agent, text: string): void {
  agent.followup(createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } }))
}

/**
 * Stream shape observed in production (Qwen3.8-27B cut at the 32768 output
 * token ceiling): a completed text block, then a tool call whose arguments
 * were truncated — the stream ends with a `max-tokens` finish, no
 * tool-call `block-end`. The adapter still projects both blocks into
 * replayState, as pi-ai does for the full response.
 */
function truncatedToolCallStream(): StreamChunk[] {
  return [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text: 'partial answer' },
    { type: 'block-end', index: 0, block: { type: 'text', text: 'partial answer' } },
    { type: 'block-start', index: 1, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 1, id: CallId('c1'), name: 'exec', argumentsDelta: '{"cmd":"l' },
    { type: 'usage', usage: { inputTokens: 10, outputTokens: 32768 } },
    {
      type: 'finish',
      reason: { kind: 'max-tokens' },
      replayState: {
        api: 'openai-completions',
        provider: 'mock',
        model: 'm',
        stopReason: 'length',
        responseId: 'resp-1',
        blocks: [
          { type: 'text', text: 'partial answer' },
          { type: 'tool-call', id: 'c1', name: 'exec', arguments: '{"cmd":"long…"}' },
        ],
      },
    },
  ]
}

describe('max-tokens finish and adapter replay state', () => {
  it('does not persist replay state for a truncated stream (content and replayState must stay consistent)', async () => {
    const adapter = new MockAdapter([truncatedToolCallStream()])
    const ctx = await harness(adapter)
    const agent = ctx.agentLoop.create(SessionId('max-tokens-replay'), { provider: 'mock', model: 'm' })

    send(agent, 'go')
    await waitForIdle(ctx, agent)

    const recorded = agent.session.events.find(event => event.type === 'assistant/message')
    expect(recorded?.type).toBe('assistant/message')
    const message = (recorded as { data: { message: { content: { type: string }[], source: { kind: string; replayState?: unknown } } } }).data.message
    // BlockAssembler contract: the truncated tool call is dropped from content…
    expect(message.content.map(block => block.type)).toEqual(['text'])
    // …so the adapter replay state (which still claims two blocks) must not
    // be persisted alongside it, or the next replay of this session throws
    // INVALID_REPLAY_STATE.
    expect(message.source.replayState).toBeUndefined()
  })

  it('still ends the turn with the max-tokens reason', async () => {
    const adapter = new MockAdapter([truncatedToolCallStream()])
    const ctx = await harness(adapter)
    const agent = ctx.agentLoop.create(SessionId('max-tokens-replay-turn-end'), { provider: 'mock', model: 'm' })

    send(agent, 'go')
    await waitForIdle(ctx, agent)

    const turnEnd = agent.session.events.find(event => event.type === 'turn/end')
    expect(turnEnd?.type).toBe('turn/end')
  })
})
