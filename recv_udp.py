"""
Test script to receive UDP packets

Listens on a specified port and tries to read (unpack) TB packets.

"""
import argparse
import time
import json
import logging
import numpy as np
import socket
import read
import write
import utils
import concurrent.futures

logging.basicConfig(format="%(levelname)s:%(asctime)s:%(name)s:%(message)s", datefmt="%H:%M:%S")

logger = logging.getLogger('PyTB')
logger.setLevel(logging.INFO)

RAW_BUFFER_LENGTH = 1024
UNPACKED_BUFFER_LENGTH = 1024

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('port', type=int, help='Port to listen for UDP packets to')
    parser.add_argument('json', type=str, help="Path to json with specifications for dump")
    parser.add_argument('--filename', type=str, default=time.strftime("%Y%M%dT%H%M%S") + '.hdf5', help='Name of HDF5 file to write')
    parser.add_argument('--n_proc', type=int, default=5, help='Number of processes to use for unpacking packets.') # note actual number of procs is this + 2 for receiver & writer
    parser.add_argument('--timeout', type=int, default=30, help='Timeout length to wait for packets (in seconds).')
    parser.add_argument('--debug', action='store_true', help='Produce debug plots')
    parser.add_argument('--log', action='store_true', help='Store logging output to file.')

    args = parser.parse_args()

    filename = args.filename
    with open(args.json, 'r') as json_buffer:
        specifications = json.load(json_buffer)
        for key, d in specifications.items():
            MIN_RSN = d['rsn_start'] # TODO: make antenna-specific?

    if args.log: # log to file
        logger.addHandler(logging.FileHandler(filename.replace('.hdf5', '.log')))

    logger.info(f"Starting new dump to file {filename}")
    ## Set up UDP socket
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("", args.port))
    receiver.settimeout(args.timeout) # Time out (raises error) after not receiving anything for 30 s

    launch_time = time.time()
    n_packets = 0
    n_buffers = max(1, args.n_proc) # need at least one buffer
    raw_buffers = []
    unpacked_buffers = []
    logger.info("Creating SharedBuffers...")
    for i in range(n_buffers):
        raw_buffers.append(
            utils.SharedBuffer(
                f'TB-RAW-{i:06d}', create=True, shape=(RAW_BUFFER_LENGTH,),
                dtype='S7000', metadata_shape=(RAW_BUFFER_LENGTH, 2)))
        unpacked_buffers.append(
            utils.SharedBuffer(
                f'TB-UNP-{i:06d}', create=True, shape=(UNPACKED_BUFFER_LENGTH, 2000, 2),
                dtype=np.int16, metadata_shape=(UNPACKED_BUFFER_LENGTH, 2)
            )
        )

    # start processes to unpack & write TBuf data
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(args.n_proc, 2)) as executor:
        logger.info(f"Start {len(raw_buffers)} unpacking processes...")
        executor.map(
            read.unpack_to_buffer,
            [(i.name, j.name) for (i, j) in zip(raw_buffers, unpacked_buffers)]
        )
        logger.info("Start writing process")
        executor.submit(
            write.write_to_hdf5,
            filename, [buf.name for buf in unpacked_buffers], specifications)

        logger.info(f"Start listening at port {args.port}")
        # listen for incoming UDP packets
        while True:
            try: # add logic to check for completeness
                raw_packet, sender_address = receiver.recvfrom(7066)
                hdr = read.unpack_raw_header(raw_packet[42:66])
                index = hdr['antenna_input_index'], (hdr['RSN'] - MIN_RSN) // 2000 # rsn needs to be converted to index!
                logger.info(f"Received packet with index {index} and length {len(raw_packet)}")
                raw_buffers[n_packets % n_buffers].put(raw_packet[66:], index)
                n_packets += 1
            except TimeoutError: #TODO: add exception for 'faulty' packets
                receiver.close()
                break
            finally:
                logger.info("Closing raw buffers...")
                for buf in raw_buffers:
                    buf.close()
                logger.info("Closing unpacked buffers")
                for buf in unpacked_buffers: # unpacked_buffers should be 'owned' by unpacking process
                    buf.close()

    logger.info(f'Received {n_packets} packets!')