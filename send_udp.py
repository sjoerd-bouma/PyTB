"""
Test script to send UDP packets

Currently reads a single TB packet from a tcpdump.txt file as input,
and will send a given number of those packets via UDP

"""
import argparse
import re
import time
import logging
import socket
import struct

from read import HEADER_FORMAT

# import write
logging.basicConfig(format="%(levelname)s:%(asctime)s:%(name)s:%(message)s", datefmt="%H:%M:%S")

logger = logging.getLogger('PyTB')
logger.setLevel(logging.INFO)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('input', nargs='+', help='Input tcpdump txt file(s)')
    parser.add_argument('port', type=int, help='Port to send UDP packets to')
    parser.add_argument('--n', type=int, default=100000, help='Number of packets to send')
    parser.add_argument('--debug', action='store_true', help='Produce debug plots')
    parser.add_argument('--log', action='store_true', help='Store logging output to file.')

    args = parser.parse_args()

    filename = time.strftime("%Y%M%dT%H%M%S") + '.hdf5'

    if args.log: # log to file
        logger.addHandler(logging.FileHandler(filename.replace('.hdf5', '.log')))

    ## to find UDP packets in the tcpdump file,
    ## we use regex to match to the start of a packet
    packet_start_re = re.compile(
        '\s+\d+\.\d+\.\d+\.\d+\.\d+ > \d+\.\d+\.\d+\.\d+\.\d+.*UDP.*')
    ## matches 0.0.0.0.0 > 10.99.0.254.5000 (...) UDP (...)
    ## or any other two addresses

    for inputfile in args.input:
        with open(inputfile, 'r') as f:
            lines = f.readlines()

        current_packet = bytes()
        found_packet = False
        for l in lines:
            if not found_packet:
                found_packet = bool(packet_start_re.match(l))
                continue
            else: # we're reading a packet!
                # convert the tcpdump line to bytes
                # We assume that if this fails, we're at the end of a packet
                try:
                    l_stripped = l.split(': ')[1].split('  ')[0].replace(' ', '')
                    current_packet += bytes(
                        [
                            int(l_stripped[2*i:2*i+2], 16)
                            for i in range(len(l_stripped) // 2)])
                except Exception: # we've probably reached the end of the packet
                    break


    ## Set up UDP socket
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    header_bytes = current_packet[42:66]
    header_unpacked = list(struct.unpack(HEADER_FORMAT, header_bytes))
    send_headers = []
    for i in range(args.n):
        header_unpacked[-1] += 2000
        send_headers.append(
            current_packet[:42] + struct.pack(HEADER_FORMAT, *header_unpacked)
        )

    t0 = time.time()
    for i in range(args.n):
        sender.sendto(send_headers[i] + current_packet[66:], ("127.0.0.1", args.port))
        # time.sleep(1e-5) # send one packet per 50 us
    logger.info(f'Finished sending {args.n} packets in {time.time() - t0:.6f} s!')



