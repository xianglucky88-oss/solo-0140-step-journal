from hashlib import sha256
from hmac import compare_digest
from .json_codec import decode, encode


VERSION = 1


def pack(sequence, snapshot):
    body = {'version': VERSION, 'sequence': sequence, 'snapshot': snapshot}
    return encode({'body': body, 'sha256': sha256(encode(body)).hexdigest()})


def unpack(raw, expected):
    try:
        envelope = decode(raw)
        body = envelope['body']
        checksum = envelope['sha256']
        if not isinstance(checksum, str) or not checksum.isascii() or not compare_digest(checksum, sha256(encode(body)).hexdigest()):
            raise ValueError('checkpoint checksum mismatch')
        if type(body['version']) is not int or body['version'] != VERSION or type(body['sequence']) is not int or body['sequence'] != expected:
            raise ValueError('checkpoint version or sequence mismatch')
        if not isinstance(body['snapshot'], dict) or body['snapshot']['state']['batches'] != expected:
            raise ValueError('checkpoint state and sequence disagree')
        return body['snapshot']
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid checkpoint envelope') from exc
