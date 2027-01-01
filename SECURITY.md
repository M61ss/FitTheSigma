# Security

Please report vulnerabilities privately with
[GitHub's form](https://github.com/M61ss/FitTheSigma/security/advisories/new), not in a public issue. Say what you
found and how to repeat it. This is a volunteer project: expect an answer within about two weeks. Fixes go in the latest
version.

## What the app promises

- Opening a project or a data file never runs code from it. Formulas are checked against a list of allowed operations,
  and formats that can contain code, such as pickle, are not read.
- The app does not connect to the network. Links in the Help menu open in your browser.

A way around either is a vulnerability.

## What it does not promise

Scripts and console commands are ordinary Python with your permissions. They run only when you press Run. Read a script from
someone else before running it.
