# knowledge-distiller

Turns a YouTube video into a compact, readable record of its most important content, kept in sync across all of the owner's devices.

## Language

**Video**:
A single YouTube video, identified by its video ID, regardless of which URL form was used to submit it.
_Avoid_: Link, clip

**Transcript**:
The full text of what is said in a Video, with timestamps. Taken from the Video's captions when available, otherwise produced by transcribing its audio.
_Avoid_: Subtitles, text

**Summary**:
Two to three sentences, always in German, stating what a Video is about and its core message.
_Avoid_: TL;DR, abstract

**Key Point**:
One of the most important statements of a Video (five to ten by default, configurable), in German, linked to the moment in the Video where it is made.
_Avoid_: Takeaway, highlight, bullet

**Digest**:
The distilled record of one Video: its metadata, Summary and Key Points, with a reference to its Transcript. The Transcript itself is kept separately and is not part of the Digest.
_Avoid_: Note, result, summary (for the whole record)
