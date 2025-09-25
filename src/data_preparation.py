import logging
import regex
from Bio import SeqIO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

FWD_PRIMER = "CCAGCASCYGCGGTAATTCC"
REV_PRIMER = "ACTTTCGTTCTTGATYRA"

def find_and_extract_v4_fuzzy(sequence):
    rev_comp_primer_iupac = "TYRAATCAAGAACGAAAGT" 
    rev_comp_pattern_iupac = rev_comp_primer_iupac.replace("Y", "[CT]").replace("R", "[AG]")
    fwd_pattern_iupac = FWD_PRIMER.replace("Y", "[CT]").replace("S", "[GC]")
    
    fwd_pattern = f"({fwd_pattern_iupac}){{s<=2,d<=2,i<=2}}"
    rev_pattern = f"({rev_comp_pattern_iupac}){{s<=2,d<=2,i<=2}}"

    fwd_match = regex.search(fwd_pattern, sequence)
    rev_match = regex.search(rev_pattern, sequence)

    if fwd_match and rev_match:
        start, end = fwd_match.end(), rev_match.start()
        if start < end:
            return sequence[start:end]
    return None

def prepare_data(input_fasta, output_fasta, min_len=200, max_len=500):
    logger.info(f"Starting unified data preparation on {input_fasta}...")
    eukaryote_count, v4_count = 0, 0

    with open(output_fasta, "w") as out_handle:
        for i, record in enumerate(SeqIO.parse(input_fasta, "fasta")):
            if "Eukaryota" in record.description:
                eukaryote_count += 1
                seq = str(record.seq).upper()
                v4_barcode = find_and_extract_v4_fuzzy(seq)
                
                if v4_barcode and (min_len <= len(v4_barcode) <= max_len):
                    record.id = f"V4_{record.id}"
                    record.description = record.description.replace(str(record.seq), "")
                    record.seq = v4_barcode
                    SeqIO.write(record, out_handle, "fasta")
                    v4_count += 1
                    if v4_count > 0 and v4_count % 5000 == 0:
                        logger.info(f"Scanned {i+1} records... Extracted {v4_count} V4 barcodes...")

    logger.info("\n--- Data Preparation Complete ---")
    logger.info(f"Total Eukaryotic sequences scanned: {eukaryote_count}")
    logger.info(f"Total V4 barcodes extracted: {v4_count}")
    logger.info(f"Final training dataset saved to: {output_fasta}")