# Observation
- Every text is extracted properly, except for the CC image in page 1. &rarr; **Unnecessary, didn't fix.**
- The "別添" text is usually last text in the file. &rarr; **Seems to not affect anything.**
- The table is causing alot of linebreaks. &rarr; **Each cell is a line. 
At least the wrapped cell's linebreak is fixed.**
- The PDF is causing unnecessary linebreaks. &rarr; **Since every actual linebreak is followed by a space, we can
remove the stray linebreak caused by the PDF wrapping text.**
- Hyperlinks are not relevant. &rarr; **Did nothing to it.**
# Strategy
- For this parsing phase, I extracted the raw text, cleaned text, the character count, and also the page number.