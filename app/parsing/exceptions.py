"""Custom exceptions for parsing edge cases."""

class ParsingError(Exception):
    """Base class for resume parsing errors."""
    pass


class EmptyDocumentError(ParsingError):
    """Raised when the document contains no extractable text."""
    pass


class CorruptedFileError(ParsingError):
    """Raised when a file cannot be parsed or read due to corruption."""
    pass


class ScannedPDFError(ParsingError):
    """Raised when a PDF is detected as an image-only / scanned document without text layer."""
    pass
