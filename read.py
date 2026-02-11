"""
Module to read in transient-buffer (TB) raw data packets

"""
import numpy as np
import struct
import logging

np.set_printoptions(threshold=25) # for printing debug info

logging.basicConfig(format="%(levelname)s:%(asctime)s:%(name)s:%(message)s", datefmt="%H:%M:%S")

logger = logging.getLogger('PyTB.read')

# convert 1-bit f_adc to sampling rate in GHz
sampling_rate_from_f_adc = {0: 0.16, 1: 0.2}

# constant arrays to convert tightly-packed 14-bit data to 16-bits
sign_conversion = np.array([0, 2**13], dtype=np.int16)
bit_multiplier = np.array([0,] + [2**k for k in range(12, -1, -1)], dtype=np.int16)

def unpack_source_info(source_info: int) -> dict:
    """
    Unpack source info into dictionary

    Unpacks the information contained in the long integer
    source info into its labelled components, as described in
    section 3.9.3 L3-SDP to L2-CEP: Transient raw data
    of the LOFAR2.0 STAT to CEP Interface Control Document

    Parameters
    ----------
    source_info : int
        Short (2-byte) integer from raw data packet header

    Returns
    -------
    dict
        Dictionary with the following entries:

        - 'gn_index': global node index (8-bit, used for debugging)
        - 'sample_width': number of bits per sample (4-bit, usually 14);
          note that a 16-bit sample width is stored as 0
        - 'f_adc': bool encoding the sampling rate used
          (0 for 160 MHz, 1 for 200 MHz)
        - 'nyquist_zone_index': index of the Nyquist zone (2-bit)
          0 indicates first Nyquist zone, 1 second Nyquist zone, etc.
        - 'antenna_band_index': 1-bit, 0 for Low Band, 1 for High Band

    """
    # extract bits n+m:n (inclusive) by dividing by 2**n,
    # then take only m+1 bits by using modulo 2**(m+1)
    source_info_dict = dict(
        gn_index = source_info % 2**8,
        sample_width = source_info // 2**8 % 2**4,
        f_adc = source_info // 2**11 % 2,
        nyquist_zone_index = source_info // 2**12 % 4,
        antenna_band_index = source_info // 2**14
    )

    return source_info_dict

def unpack_raw_header(header : bytes, assert_valid : bool = True) -> dict:
    """
    Unpack transient-buffer (TB) header to Python dict.

    Parameters
    ----------
    header : bytes
        The 24-byte transient raw data header.
    assert_valid : bool, default True
        If True, assert that the 'marker', 'version_id', and 'nof_raw_data_per_packet'
        conform to expected values for TB packets.

    Returns
    -------
    dict
        A dict containing the information in the raw data header,
        with the following keys:

        - 'marker' (should be b'r' for raw TB data)
        - 'version_id'
        - 'observation_id'
        - 'station_info'
        - 'source_info' (can be further unpacked using `unpack_source_info`)
        - 'antenna_input_index'
        - 'nof_raw_data_per_packet'
        - 'RSN' (raw sequence number)

    """
    hdr_dict = dict(zip(
        [
            'marker', 'version_id', 'observation_id', 'station_info',
            'source_info', 'antenna_input_index',
            'nof_raw_data_per_packet', 'RSN'],
        struct.unpack('>cBIHHxxxBHQ', header)))

    if assert_valid:
        assert hdr_dict['marker'] == b'r', f"Expect marker 'b'r' but found {hdr_dict['marker']}."
        assert hdr_dict['version_id'] == 2, f"Expect version_id '2' but found {hdr_dict['version_id']}."
        assert hdr_dict['nof_raw_data_per_packet'] == 2000, f"Expect 2000 samples per packet but header claims {hdr_dict['nof_raw_data_per_packet']}."

    return hdr_dict


def unpack_raw_payload(payload: bytes, out=None) -> np.ndarray:
    """
    Unpack tightly-packed transient-buffer bytes into numpy int16 array

    Parameters
    ----------
    payload : bytes
        The transient buffer payload (7000 bytes)
    out : ndarray, optional
        If specified, store the output in the specified array.
        This is passed to ``np.dot``, see docstring there for further info.

    Returns
    -------
    np.ndarray
        The data in the array, as signed 16-bit integers,
        in a numpy array of shape (2000, 2) = (samples, polarizations)

    Notes
    -----
    The raw transient-buffer (TB) data consists of 7000 bytes
    of tightly-packed 14-bit waveform data. This function takes
    the raw bytes as an input, and extracts the 14-bit data by
    treating sets of 4 samples (7 bytes + 1 zero-padding byte)
    as 64-bit unsigned integers, and applying appropriate shifting
    / masking to return the 2000 x 2 (samples x polarizations).
    """
    bit_array = np.unpackbits(np.frombuffer(payload, dtype=np.uint8)).reshape((-1, 2, 14))
    values = np.dot(bit_array, bit_multiplier, out=out)
    values -= sign_conversion[bit_array[..., 0]]

    return values

def parse_packet(packet : bytes) -> dict:
    """
    Convert UDP transient raw data packet

    Parameters
    ----------
    packet : bytes
        The 7066-byte transient raw data packet

    Returns
    -------
    dict
        Dictionary containing the raw transient data
        header and data
    """

    assert len(packet) == 7066, f"Expect packet of length 7066 bytes, but input has length {len(packet)}"

    results_dict = dict(
        header = unpack_raw_header(packet[42:66]),
        data = unpack_raw_payload(packet[66:])
    )
    return results_dict
