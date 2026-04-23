import { renderToString } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import App from './App'

describe('App UI shell', () => {
  it('renders the import and policy controls as a hideable menu', () => {
    const html = renderToString(<App />)

    expect(html).toContain('<details>')
    expect(html).toContain('Import and redaction policy')
    expect(html).toContain('Import text file')
    expect(html).toContain('Example import text')
    expect(html).toContain('Example policy')
    expect(html).toContain('Strict full redaction')
    expect(html).toContain('Contact details only')
    expect(html).toContain('Secrets and accounts')
    expect(html).toContain('Threshold')
    expect(html).toContain('Job title: VP of Finance')
    expect(html).toContain('custom label &quot;job title&quot; = not supported by this model')
    expect(html).toContain('person')
    expect(html).toContain('secret')
    expect(html).toContain('Labels: [PERSON] sent [EMAIL] about [SECRET].')
  })

  it('keeps output unavailable until a document has been processed', () => {
    const html = renderToString(<App />)

    expect(html).toContain('id="tab-output"')
    expect(html).toContain('disabled="">')
  })
})
