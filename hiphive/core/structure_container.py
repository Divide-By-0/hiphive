'''
This module provides functionality for storing structures and their fit
matrices together with target forces and displacements
'''

import pickle
import numpy as np
from collections import OrderedDict
from ase.calculators.singlepoint import SinglePointCalculator
from hiphive.core.force_constant_model import ForceConstantModel
from hiphive.core.utilities import atoms_equals
from hiphive.io.logging import logger
logger = logger.getChild('structure_container')


class StructureContainer:
    '''This class serves as a container for ase-atoms objects, their fit
    properties and their fit_matrix

    Attributes
    -----------
    _cs : :class:`hiphive.ClusterSpace`
        ClusterSpace object which is the basis for the container
    _structure_list : list
        List of all :class:`hiphive.core.structure_container.FitStructure`
    _previous_fcm : :class:`hiphive.core.force_constant_model.ForceConstantModel`
        old fcm object used for last fit_matrix calculation
    _previous_atoms: ASE-atoms-object
        old atoms object used in last fit_matrix calculation, is used to
        decided if old_fcm can be used for a new structure or not.
    '''

    def __init__(self, cs, atoms_list=None):
        '''
        Parameters
        -----------
        cs : :class:`hiphive.ClusterSpace`
            ClusterSpace object which is the basis for the container
        atoms_list : list
            list with atoms object which will be added to the container
        '''
        self._cs = cs.copy()

        self._previous_fcm = None
        self._previous_atoms = None

        # Add atoms from atoms_list
        self._structure_list = []
        if atoms_list is not None:
            if not isinstance(atoms_list, list):
                raise ValueError('atoms_list must be list or None.')
            for atoms in atoms_list:
                self.add_structure(atoms)

    def __len__(self):
        return len(self._structure_list)

    def __getitem__(self, ind):
            return self._structure_list[ind]

    def get_structure_indices(self, user_tag):
        ''' Get structure indices via user_tag

        Parameters
        ----------
        user_tag : str
            user_tag used for selecting structures

        Returns
        -------
        list
            List of structures with corresponding user_tag
        '''
        return [i for i, s in enumerate(self) if s.user_tag == user_tag]

    @staticmethod
    def load_from_file(f):
        '''Load a StructureContainer object from a pickle file.

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to load from (file object)

        Returns
        -------
        StructureContainer object
            the original object as stored in the file
        '''
        if isinstance(f, str):
            return pickle.load(open(f, 'rb'))
        else:
            try:
                return pickle.load(f)
            except Exception:
                raise Exception('Failed loading from file.')

    def get_cluster_space(self):
        ''' Returns a copy of the ClusterSpace object.

        Returns
        -------
        :class:`hiphive.ClusterSpace`
            copy of the ClusterSpace object in the container
        '''
        return self._cs.copy()

    def save_to_file(self, f):
        '''Save a StructureContainer instance to a pickle file.

        Parameters
        ----------
        f : str or file object
            name of input file (str) or stream to load from (file object)
        '''
        if isinstance(f, str):
            pickle.dump(self, open(f, 'wb'))
        else:
            try:
                pickle.dump(self, f)
            except Exception:
                raise Exception('Failed writing to file.')

    def add_structure(self, atoms, user_tag=None, compute_fit_matrix=True):
        '''Add a structure to the container.

        Parameters
        ----------
        atoms : ASE Atoms object
            the structure to be added; the Atoms object must contain
            supplementary per-atom arrays with displacements and forces
        user_tag : str
            custom user tag to identify structure
        compute_fit_matrix : bool
            if True, fit_matrix is computed
        '''

        atoms_copy = atoms.copy()

        # atoms object must contain displacements and forces
        if 'displacements' not in atoms_copy.arrays.keys():
            logger.warning('Skipping atoms, no displacements found')
            return
        if 'forces' not in atoms_copy.arrays.keys():
            if isinstance(atoms.calc, SinglePointCalculator):
                atoms_copy.new_array('forces', atoms.get_forces())
            else:
                logger.warning('Skipping atoms, no forces found')
                return

        # check if an identical atoms object already exists in container
        for i, structure in enumerate(self._structure_list):
            if atoms_equals(atoms_copy, structure.atoms):
                logger.warning('Skipping atoms, appears equal to structure'
                               ' {}'.format(i))
                return

        logger.info('Adding atoms')
        structure = FitStructure(atoms_copy, user_tag)
        if compute_fit_matrix:
            M = self._compute_fit_matrix(structure.atoms)
            structure.set_fit_matrix(M)
        self._structure_list.append(structure)

    def update_fit_data(self):
        '''Compute the fit matrices for each structure which is not
        fit_ready'''
        for structure in self._structure_list:
            if not structure.fit_ready:
                M = self._compute_single_cluster_matrix(structure.atoms)
                structure.set_fit_matrix(M)

    def get_fit_data(self, structures=None):
        '''Return fit data for structures. The fit matrices and target forces
        for the structures are stacked into numpy arrays.

        Parameters
        ----------
        structures: list, tuple
            list of integers corresponding to structure indicies. Defaults to
            None and in that case returns all fit data available.

        Returns
        -------
        numpy array, numpy array
            stacked fit matrices, stacked target forces for the structures
        '''
        if structures is None:
            M_list = [s.fit_matrix
                      for s in self._structure_list if s.fit_ready]
            f_list = [s.forces.flatten()
                      for s in self._structure_list if s.fit_ready]
        else:
            M_list, f_list = [], []
            for i in structures:
                if not self._structure_list[i].fit_ready:
                    raise ValueError('Structure {} is not fit ready'.format(i))
                M_list.append(self._structure_list[i].fit_matrix)
                f_list.append(self._structure_list[i].forces.flatten())

        if len(M_list) == 0:
            logger.warning('No available fit data for {}'.format(structures))
            return np.array([]), np.array([])
        return np.vstack(M_list), np.hstack(f_list)

    def print_structures(self):
        ''' Print basic information about each structure in structure list '''
        print(self._get_str_structure_list())

    def __str__(self):
        s = []
        s.append('ClusterSpace'.center(40, '=') + '\n' + str(self._cs))
        if len(self._structure_list) > 0:
            s.append(self._get_str_structure_list())
        return '\n\n'.join(s)

    def __repr__(self):
        return str(self)

    def _get_str_structure_list(self):
        ''' Return formatted string of the structure list '''
        def repr_structure(index, structure):
            fields = OrderedDict([
                ('index',     '{:^4}'.format(index)),
                ('user-tag',  '{:^24}'.format(structure.user_tag)),
                ('num-atoms',  '{:^5}'.format(len(structure))),
                ('fit-ready', '{:^5}'.format(str(structure.fit_ready))),
                ('avg-disp',   '{:7.4f}'.format(
                    np.mean(np.abs(structure.displacements)))),
                ('avg-force',  '{:7.4f}'.format(
                    np.mean(np.abs(structure.forces))))])
            s = []
            for name, value in fields.items():
                n = max(len(name), len(value))
                if index < 0:
                    s += ['{s:^{n}}'.format(s=name, n=n)]
                else:
                    s += ['{s:^{n}}'.format(s=value, n=n)]
            return ' | '.join(s)

        str_structure_list = []
        dummy = self._structure_list[0]
        n = len(repr_structure(-1, dummy))
        str_structure_list.append('Structures'.center(n, '='))
        str_structure_list.append(repr_structure(-1, dummy))
        str_structure_list.append(''.center(n, '-'))

        for i, structure in enumerate(self._structure_list):
            str_structure_list.append(repr_structure(i, structure))
        return '\n'.join(str_structure_list)

    def _compute_fit_matrix(self, atoms):
        ''' Compute fit matrix for a single atoms object '''
        logger.info('Computing fit matrix')
        if atoms != self._previous_atoms:
            logger.info('  Building new FCM object')
            self._previous_atoms = atoms.copy()
            self._previous_fcm = ForceConstantModel(atoms, self._cs)
        else:
            logger.info('  Reusing old FCM object')
        return self._previous_fcm.get_fit_matrix(atoms.get_array('displacements'))


class FitStructure:
    '''This class holds an atoms object with displacements and forces as well as
    the fit matrix.
    '''
    def __init__(self, atoms, user_tag=None, fit_matrix=None):
        '''
        Parameters
        ----------
        atoms : ASE Atoms object
            supercell structure
        user_tag : str
            custom user tag
        fit_matrix : numpy array
            fit matrix; numpy array with `shape[0] = 3 * len(atoms)`
        '''
        self._fit_ready = False
        self._atoms = atoms
        self._user_tag = user_tag
        self.set_fit_matrix(fit_matrix)

    @property
    def fit_matrix(self):
        '''numpy array : the fit matrix'''
        return self._fit_matrix

    @property
    def atoms(self):
        '''ASE Atoms object : supercell structure'''
        return self._atoms

    @property
    def forces(self):
        '''numpy array : forces'''
        return self._atoms.get_array('forces')

    @property
    def displacements(self):
        '''numpy array : atomic displacements'''
        return self._atoms.get_array('displacements')

    @property
    def fit_ready(self):
        '''boolean : True if the structure is prepared for fitting, i.e. the
        fit matrix is available'''
        return self._fit_ready

    @property
    def user_tag(self):
        return str(self._user_tag)

    def set_fit_matrix(self, fit_matrix):
        '''Set the fit matrix.

        Parameters
        ----------
        fit_matrix : numpy array
            fit matrix for this structure; numpy array with `shape[0] = 3 *
            len(atoms)`
        '''
        if fit_matrix is not None:
            if fit_matrix.shape[0] == len(self._atoms) * 3:
                self._fit_matrix = fit_matrix
                self._fit_ready = True
        else:
            self._fit_matrix = None

    def __len__(self):
        return len(self._atoms)

    def __str__(self):
        s = []
        s.append('atoms: {}'.format(self.atoms))
        s.append('user_tag: {}'.format(self.user_tag))
        s.append('fit_ready: {}'.format(self.fit_ready))
        return '\n'.join(s)

    def __repr__(self):
        return str(self)
