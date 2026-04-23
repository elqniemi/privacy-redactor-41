import { describe, expect, it } from 'vitest'
import {
  buildRedactedText,
  buildRedactionDetails,
  buildSegments,
  formatRedactionDetails,
  maskText,
  type Entity,
} from './redaction'

describe('maskText', () => {
  it('masks non-whitespace glyphs while preserving whitespace', () => {
    expect(maskText('Ada Lovelace\n+1 555')).toBe('███ ████████\n██ ███')
  })
})

describe('buildSegments', () => {
  it('builds ordered text and redacted segments from entity offsets', () => {
    const text = 'Email ada@example.com today.'
    const entities: Entity[] = [
      {
        entity_group: 'private_email',
        score: 0.99,
        word: 'ada@example.com',
        start: 6,
        end: 21,
      },
    ]

    expect(buildSegments(text, entities)).toEqual([
      { type: 'text', text: 'Email ', start: 0, end: 6 },
      {
        type: 'redacted',
        text: 'ada@example.com',
        label: 'private_email',
        score: 0.99,
        start: 6,
        end: 21,
      },
      { type: 'text', text: ' today.', start: 21, end: 28 },
    ])
  })

  it('falls back to forward word matching when offsets are missing', () => {
    const text = 'Call Ada. Then call Ada again.'
    const entities: Entity[] = [
      { entity_group: 'private_person', score: 0.91, word: ' Ada' },
      { entity_group: 'private_person', score: 0.92, word: ' Ada' },
    ]

    const segments = buildSegments(text, entities)
    expect(segments.filter((s) => s.type === 'redacted')).toEqual([
      {
        type: 'redacted',
        text: 'Ada',
        label: 'private_person',
        score: 0.91,
        start: 5,
        end: 8,
      },
      {
        type: 'redacted',
        text: 'Ada',
        label: 'private_person',
        score: 0.92,
        start: 20,
        end: 23,
      },
    ])
  })

  it('applies score and label policy filters before segmenting', () => {
    const text = 'Ada sent ada@example.com'
    const entities: Entity[] = [
      { entity_group: 'private_person', score: 0.4, word: 'Ada', start: 0, end: 3 },
      {
        entity_group: 'private_email',
        score: 0.95,
        word: 'ada@example.com',
        start: 9,
        end: 24,
      },
    ]

    const segments = buildSegments(text, entities, {
      minScore: 0.8,
      includedLabels: ['private_email'],
    })

    expect(segments).toEqual([
      { type: 'text', text: 'Ada sent ', start: 0, end: 9 },
      {
        type: 'redacted',
        text: 'ada@example.com',
        label: 'private_email',
        score: 0.95,
        start: 9,
        end: 24,
      },
    ])
  })
})

describe('redacted text and details', () => {
  it('supports label replacement and fixed-width masked replacement', () => {
    const segments = buildSegments('Line 1: Ada\nLine 2: +1 555', [
      { entity_group: 'private_person', score: 0.9, word: 'Ada', start: 8, end: 11 },
      { entity_group: 'private_phone', score: 0.8, word: '+1 555', start: 20, end: 26 },
    ])

    expect(buildRedactedText(segments, 'labels')).toBe(
      'Line 1: [PERSON]\nLine 2: [PHONE]',
    )
    expect(buildRedactedText(segments, 'masked')).toBe('Line 1: ███\nLine 2: ██ ███')
  })

  it('exports full redaction details in json, csv, and text formats', () => {
    const segments = buildSegments('Token: secret,value', [
      { entity_group: 'secret', score: 0.875, word: 'secret,value', start: 7, end: 19 },
    ])
    const details = buildRedactionDetails(segments, 'labels')

    expect(formatRedactionDetails(details, 'json')).toContain('"text": "secret,value"')
    expect(formatRedactionDetails(details, 'csv')).toContain('"secret,value"')
    expect(formatRedactionDetails(details, 'txt')).toContain('range: 7-19')
  })
})
