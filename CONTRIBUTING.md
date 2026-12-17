# Contributing

Thanks for your interest in Treasury Yield Curve and Interest Rate Risk. This is a research
portfolio project by Ahmed Khubaib; issues and suggestions are
welcome, and small, focused pull requests are easiest to review.

## Ground rules

- Keep results honest and traceable: every number in the README must
  come from a committed results file or a script that regenerates it.
  Never present synthetic, stylized, or assumed inputs as market or
  production data.
- Results must state whether real FRED data or the clearly labeled synthetic fallback produced them; check `data_provenance` in the results summaries before quoting numbers.
- Use American spelling in documentation and code comments.
- Do not commit credentials, personal data, or proprietary material.

## Development

1. Install dependencies as described in the README's reproducibility
   section.
2. Make your change, keeping the existing module structure and style.
3. Run the test suite and make sure it passes:

   ```bash
   python -m unittest discover -s tests -v
   ```

4. If your change affects reported results, regenerate the results
   files with the documented scripts and update the README numbers to
   match, noting the change in `CHANGELOG.md`.
