## define feature specific mapping functions for processing
## Alphafold and MD simulation derived interaction characteristics.
##
## (C) P. Sykacek 2026 <peter.sykacek@boku.ac.at>

import numpy as np
import pandas as pd

MINVAL=10.0**-101
CNTPRIOR=1

def saflog(x, minval=MINVAL):
    ## take safe natural logarithm
    if type(x) != type(np.array([])):
        x=np.array(x)
    x[x<minval]=minval   
    return np.log(x)

def logit(P, minval=MINVAL):
    ## calculate safe logit
    if type(P) != type(np.array([])):
        P=np.array(P)
    noP=np.logical_or(P>1.0, P<0.0)
    if np.sum(noP)>0:
        Exception("Applying logit requires values between 0 and 1!")
    return saflog(P)-saflog(1-P)

keep = lambda x:x
## safe log for counts with minimum value 1
## which we add to make sure that all counts
## use the same offset
saflog4cnt= lambda x, minval=CNTPRIOR: saflog(x+CNTPRIOR) 

## define all mappings for dataframe columns which need processing.
## processing will only apply a mapping, if the column name appears
## in procdict. To have a complete documentation of all possible
## physicochemical characteristics we provide a complete description
## of all features including those which we keep as is.
## Key "other_type" is used as a placeholder to transform features
## which have no specific transformation attached.
procdict={"MD_MMGBSA_VdW_mean":keep                  ## real
          ,"MD_MMGBSA_Elec_mean":keep                ## real
          ,"MD_MMGBSA_PolarSolv_mean":keep           ## real
          ,"MD_MMGBSA_NonPolarSolv_mean":keep        ## real
          ,"MD_RMSF_mean":keep                       ## real
          ,"Coords_RMSD_from_Centroid_CA":saflog     ## real >= 0
          ,"Prop_ResCode_ALA":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_ARG":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_ASN":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_ASP":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_CYS":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_GLN":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_GLU":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_GLY":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_HIS":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_ILE":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_LEU":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_LYS":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_MET":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_PHE":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_PRO":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_SER":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_THR":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_TRP":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_TYR":logit                  ## 0 <= real <= 1
          ,"Prop_ResCode_VAL":logit                  ## 0 <= real <= 1
          ,"Prop_AminoAcidType_A":logit              ## 0 <= real <= 1
          ,"Prop_AminoAcidType_H":logit              ## 0 <= real <= 1
          ,"Prop_AminoAcidType_NC":logit             ## 0 <= real <= 1
          ,"Prop_AminoAcidType_P":logit              ## 0 <= real <= 1
          ,"Prop_AminoAcidType_PC":logit             ## 0 <= real <= 1
          ,"Prop_AminoAcidType_SC":logit             ## 0 <= real <= 1
          ,"Prop_MD_SS_He":logit                     ## 0 <= real <= 1
          ,"Prop_MD_SS_Be":logit                     ## 0 <= real <= 1
          ,"Prop_MD_SS_Co":logit                     ## 0 <= real <= 1
          ,"Prop_hb":logit                           ## 0 <= real <= 1
          ,"Prop_pc":logit                           ## 0 <= real <= 1
          ,"Prop_ps":logit                           ## 0 <= real <= 1
          ,"Prop_sb":logit                           ## 0 <= real <= 1
          ,"Prop_ts":logit                           ## 0 <= real <= 1
          ,"Prop_vdw":logit                          ## 0 <= real <= 1
          ,"Prop_wb":logit                           ## 0 <= real <= 1
          ,"MD_MMGBSA_VdW_sum":keep                  ## real
          ,"MD_MMGBSA_Elec_sum":keep                 ## real
          ,"MD_MMGBSA_PolarSolv_sum":keep            ## real
          ,"MD_MMGBSA_NonPolarSolv_sum":keep         ## real
          ,"MD_RMSF_sum":keep                        ## real
          ,"Planarity_RMSD_CA":saflog                ## real >= 0
          ,"Coords_RMSD_from_Centroid_COM":saflog    ## real >= 0
          ,"Planarity_RMSD_COM":saflog               ## real >= 0
          ,"MD_Interface_Fraction":logit             ## 0 <= real <= 1
          ,"Interface_Length":saflog4cnt             ## int >= 0
          ,"hb":saflog4cnt                           ## int >= 0
          ,"pc":saflog4cnt                           ## int >= 0
          ,"ps":saflog4cnt                           ## int >= 0
          ,"sb":saflog4cnt                           ## int >= 0
          ,"ts":saflog4cnt                           ## int >= 0
          ,"vdw":saflog4cnt                          ## int >= 0
          ,"wb":saflog4cnt                           ## int >= 0
          ,"TotalContactCount":saflog4cnt            ## int >= 0
          ,"Contact_per_Interface":logit             ## 0 <= real <= 1
          ,"AF_Fraction_Disordered":logit            ## 0 <= real <= 1
          ,"MD_MMGBSA_total":keep                    ## real
          ,"MD_MMGBSA_Std_Dev":saflog                ## real >= 0
          ,"other_type":keep                         ## unknown type but no transfromation
          }
    

def proc_pcc4mlDIA(dfrm, procguide=procdict, unkey="other_type"):
    ## proc_pcc4mlDIA processes the dataframe dfrm acccording to the
    ## specification provided in procguide.
    ## procguide maps column names (dict keys of procguide) to
    ## funtcions which are applied on the respective dataframe column.
    ## The functions must be capable of processing entire columns and
    ## should hence be mplemented via numpy array functions.
    ##
    ## IN
    ##
    ## dfrm: an input dataframe with mlDIAMANT physicochemical properties.
    ##
    ## procguide: a dictionary which maps dfrm column names to numpy
    ##       array compatible functions. The default initialisation is
    ##       by procdict, which builds on the dfrm column names which
    ##       are created by the aggregation functions of
    ##       L. Allmesberger. For other dataframes procguide must be
    ##       adampted. To work in all situations procguide must
    ##       contain a key value specified by parameter unkey which
    ##       denotes a trnsformation that should be applied in case
    ##       dfrm has a column name which does not match any other
    ##       procguide.keys()
    ##
    ## unkey: key name which specifies the procguide entry that should
    ##       be applied for dfrm columns with unknown column names
    ##       (unknown in the sense of not explicitly specified as keys
    ##       in procguide).
    ##
    ## OUT
    ##
    ## dfrm: a transformed version of dfrm with numerical mappings applied.
    for colnam in list(dfrm):
        if colnam in procguide.keys():
            dfrm[colnam]=procguide[colnam](dfrm[colnam].to_numpy()).tolist()
        else:
            dfrm[colnam]=procguide[unkey](dfrm[colnam].to_numpy()).tolist()
    return dfrm

### data loading
### 1) column names for different processing steps
col4tmlab="Transmembrane"                      ## column name in classic_raw holding the transmembran labels                                          
col4eratelab="GMM_Label_Combined"              ## column name in classic_raw holding the evolutionary rate labels  

## input label columns to be used in function extract4ml as parameters Xcols with discardXcols=True
rem_mns_fnam="./colnams_remove_means.txt"      ## column names containing mean values
rem_sums_fnam="./colnams_remove_sums.txt"      ## column names containing sum values
## input label columns to be used in function extract4ml as parameters Xcols with discardXcols=True
keep_but_small_counts="./colnamesdropsmallcounts.txt" ## retains all but small counts 
keep_mean_props="./collnamesselmeanprops.txt"         ## retains mean values and proportions
keep_sum_props="./colnamesselsumprops.txt"            ## retains sum values and proportions (including all counts)

## column names in classic_aggregated which appeared in addition to
## the data in classic_raw interesting for prediction and unsupervised analysis
cols_from_aggregated_fnam="./extract_labels_from_raw.txt"
def getcolnams(fnam):
    ## read column names from files (for merging data and feature extraction)
    ## IN
    ##
    ## fnam: (one of the above csv files with column names)
    ##
    ## OUT
    ##
    ## colnams: a list with white space stripped column names.
    with open(fnam,"r") as f:
        string = f.read()
    colnams=[part.strip() for part in string.split(",")]
    return colnams

classic_raw="../aggregation_tabular/raw_features_untransformed_labels.csv"
## aggregasted and transformed
classic_transformed="../aggregation_tabular/aggregated_processed_features_labels.csv"
## raw data from data aggregation by L. Allmesberger (code in aggregation_T4.py)
classic_aggregated="../aggregation_tabular/aggregated_features_RAW_untransformed.csv"
## new files. BOth have the label columns included at the end.
new_aggregated="../aggregation_tabular/agg_final.csv"
new_transformed="../aggregation_tabular/agg_trans.csv"

## pool untransformed data
def readfiletopdfrm(fnam, colnams=[], ftype="csv"):
    ## reads a pandas dataframe from a file with type ftype; reduces
    ## columns and rteturns the resulting pandas dataframe.
    ##
    ## IN
    ##
    ## fnam: file name to be read
    ##
    ## colnams: column names to be reduced to. Defaults to [] which implies no reduction.
    ##
    ## ftype: file type to be read. Defaults to "csv" but can also be "tsv".
    ##
    ## OUT
    ##
    ## pdfrm: a pandas data frame as read from the file and reduced.
    if ftype=="csv":
        pdfrm=pd.read_csv(fnam)
    else:
        pdfrm=pd.read_table(fnam)
    ## reduce the dataframe:
    if len(colnams)>0:
        return pdfrm[colnams]
    else:
        return pdfrm

def mergeoncol(dfrm, dfright, colnam="ExpID", lastcols=[col4tmlab, col4eratelab]):
    ## mergeoncol merges two dataframes on column name colnam & moves
    ## after mergin lastcols to the end.
    ##
    ## IN
    ##
    ## dfrm,
    ## dfright:  compatible dataframes which contain colnam
    ##
    ## colnam: name of index column for merging.
    ##
    ## lastcols: column names which are moved to the end of th e
    ##       merged dataframe.
    ##
    ## OUT
    ##
    ## dfrm: merged dataframe.

    ## we merge on an inner join that is all "colnam" entries which
    ## are not found in df1 and df2 get discarded.
    dfrm=dfrm.merge(dfright, on=colnam)
    ## we have now got to reorder the columns such that lastcols are
    ## the last columns
    allcols=[col for col in list(dfrm) if not col in lastcols]+lastcols
    return dfrm[allcols]

def extract4ml(fname=new_transformed, iscsvfile=True, idcolnam="ExpID", Xcols=[], discardXcols=True, ycol=col4tmlab, classlabs=[col4tmlab, col4eratelab]):
    ## extracts data from the "classically" aggregasted features for
    ## machine learning. Returns a tuple (X, y, rowids, Xcolids)
    ## which describes and provides the input data and labels.
    ##
    ## IN
    ##
    ## fname: csv file name with features. Defaults to new_transformed
    ##
    ## iscsvfile: boolean indicstion whether we read a csv file or a
    ##        generic table. Defaults to True.
    ##
    ## idcolnam: name or column with row ids (entries returned as rowids)
    ##
    ## Xcols: definition of column names which end up in the retruned
    ##        input matrix X.  For discardXcols==True the entries in
    ##        Xcols are discarded. For discardXcols==False and Xcols
    ##        != [], the entries in Xcols are retained.
    ##
    ## discardXcols: Boolean which controls the handling of
    ##        Xcols. Defaults to True.
    ##
    ## ycol: name of label column which ends up in y. Defaults to
    ##        col4tmlab. If not found or empty string, y=np.array([])
    ##
    ## classlabs: label columns which together with idcolnam are
    ##        discarded from the data when creating X. Defaults to
    ##        [col4tmlab, col4eratelab]
    ##
    ## OUT
    ##
    ## tuple with
    ##
    ## (X, input values as stored in fname and extraced according to
    ##        the definition of column names which end up in X.
    ##
    ## y, target values according to the above defuinition.
    ##
    ## rowids, row ids as found in column name idcolnam
    ##
    ## Xcolids) names of the columns in X.

    if iscsvfile:
        pdfrm=pd.read_csv(fname)
    else:
        pdfrm=pd.read_table(fname)
    ## initialise Xcolids with all column names
    Xcolids=list(pdfrm)
    ## extract the rowids and the label
    if idcolnam != "" and idcolnam in Xcolids:
        rowids=pdfrm[idcolnam].to_list()
        Xcolids.remove(idcolnam)
    else:
        rowids=[]
    if ycol != "" and ycol in Xcolids:
        y=pdfrm[ycol].to_numpy()
    else:
        y=np.array([])
    ## we prepare Xcolds such that it contains only column names which should end up in X
    if discardXcols:
        ## we remove the label columns and the entries in Xcols from Xcolids
        disccols=Xcols+classlabs
        Xcolids=[colnam for colnam in Xcolids if not colnam in disccols]
    elif Xcols!=[]:
        Xcolids=Xcols
    else:
        ## drop the label collumns
        Xcolids=[colnam for colnam in Xcolids if not colnam in classlabs]
    ## finally we are ready to extract the inputs
    X=pdfrm[Xcolids].to_numpy()
    return (X, y, Xcolids, rowids)
    
        
    
    
        

testrun=False
if testrun:
    ## test the workflow.
    ## 1) read the aggregated and labelled raw data from L. Allmesberger
    dfraw=readfiletopdfrm(classic_raw)
    ## 2) read interesting columns from the unlabelled aggregated raw data
    colnams=getcolnams(cols_from_aggregated_fnam)
    dfadd=readfiletopdfrm(classic_aggregated, colnams=colnams)
    ## 3) merge the dataframes
    dfrm=mergeoncol(dfraw, dfadd)
    ## 4) write merged data to new_aggregated (no index)
    dfrm.to_csv(new_aggregated, index=False)
    ## 5) apply transformation to all relevant columns
    dfrm=proc_pcc4mlDIA(dfrm)
    ## 6) write transformed data to new_transformed
    dfrm.to_csv(new_transformed, index=False)
    ## as last step we extract the data from the csv file
    ## using the defauilt parameters extracts all features and
    ## provides the transmembrane labels as y
    (X, y, ftrnams, sampleids)=extract4ml()
    print("X.shape={0}, y.shape={1}, nr. features={2}, nr. samples={3}".format(X.shape, y.shape, len(ftrnams), len(sampleids)))

    
    
    
    
